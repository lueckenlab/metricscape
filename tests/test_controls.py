import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

import metricscape as ms


@pytest.fixture
def small() -> ad.AnnData:
    X = np.arange(16, dtype=float).reshape(8, 2)
    obs = pd.DataFrame({"batch": ["a"] * 4 + ["b"] * 4, "cell_type": ["t", "u"] * 4}, index=[f"c{i}" for i in range(8)])
    return ad.AnnData(X=X, obs=obs, layers={"normalized": X * 10})


def test_embed_cell_types(small):
    emb = ms.controls.embed_cell_types(small)
    assert emb.tolist()[:2] == [[1, 0], [0, 1]]
    jit = ms.controls.embed_cell_types_jittered(small, jitter=0.01, seed=0)
    assert np.abs(jit - emb).max() <= 0.01


@pytest.mark.parametrize("to_sparse", [False, True])
def test_shuffles_permute_within_partition(small, to_sparse):
    if to_sparse:
        small.X = sparse.csr_matrix(small.X)
    dense = lambda m: m.toarray() if sparse.issparse(m) else m
    X = dense(small.X)
    out = dense(ms.controls.shuffle_integration_by_batch(small, seed=1))
    batch = small.obs["batch"].to_numpy()
    for b in ("a", "b"):
        assert sorted(out[batch == b, 0]) == sorted(X[batch == b, 0])
    out = dense(ms.controls.shuffle_integration_by_cell_type(small, seed=1))
    ct = small.obs["cell_type"].to_numpy()
    assert sorted(out[ct == "t", 0]) == sorted(X[ct == "t", 0])
    assert sorted(dense(ms.controls.shuffle_integration(small, seed=1))[:, 0]) == sorted(X[:, 0])


def test_layer_is_used(small):
    out = ms.controls.shuffle_integration(small, layer="normalized", seed=0)
    assert sorted(out[:, 0]) == sorted(small.layers["normalized"][:, 0])


def test_pca_pads_and_handles_sparse():
    X = np.random.default_rng(0).normal(size=(30, 8))
    assert ms.controls.pca(X, n_comps=5).shape == (30, 5)
    assert np.allclose(ms.controls.pca(X[:3], n_comps=5)[:, 2:], 0)
    assert np.allclose(ms.controls.pca(X[:1], n_comps=5), 0)
    assert ms.controls.pca(sparse.csr_matrix(np.abs(X)), n_comps=5).shape == (30, 5)


def test_no_integration(small):
    adata = ms.sim.simulate_dataset(n_cells=100, n_dims=6)
    assert ms.controls.no_integration(adata, n_comps=4).shape == (100, 4)
    adata.obsm["X_pca"] = np.ones((100, 3))
    assert ms.controls.no_integration(adata, use_rep="X_pca").shape == (100, 3)


def test_no_integration_batch_pads_small_batches():
    rng = np.random.default_rng(0)
    obs = pd.DataFrame({"batch": ["a"] * 25 + ["b"] * 5}, index=[f"c{i}" for i in range(30)])
    adata = ad.AnnData(X=rng.normal(size=(30, 8)), obs=obs)
    out = ms.controls.no_integration_batch(adata, n_comps=10)
    assert out.shape == (30, 10)
    assert np.allclose(out[25:, 4:], 0)


def test_run_controls():
    adata = ms.sim.simulate_dataset(n_cells=200, n_dims=5)
    ms.controls.run_controls(adata, n_comps=4)
    for name in ms.controls.CONTROL_TYPES:
        assert adata.obsm[f"X_{name}"].shape[0] == 200
    assert adata.obsm["X_no_integration"].shape == (200, 4)
    assert adata.obsm["X_shuffle_integration"].shape == (200, 4)
    assert adata.obsm["X_embed_cell_types"].shape == (200, adata.obs["cell_type"].nunique())
    ms.controls.run_controls(adata, controls=["no_integration"], key_prefix="ctrl_", n_comps=2)
    assert adata.obsm["ctrl_no_integration"].shape == (200, 2)
