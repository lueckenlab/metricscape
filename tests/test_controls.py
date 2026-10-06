import numpy as np
import pandas as pd

import metricscape as ms


def test_embed_cell_types():
    emb = ms.controls.embed_cell_types(["b", "a", "b"])
    assert emb.tolist() == [[0, 1], [1, 0], [0, 1]]
    jit = ms.controls.embed_cell_types_jittered(["b", "a", "b"], jitter=0.01, seed=0)
    assert np.abs(jit - emb).max() <= 0.01


def test_shuffles_permute_within_partition():
    X = np.arange(12).reshape(6, 2).astype(float)
    batch = np.array([0, 0, 0, 1, 1, 1])
    out = ms.controls.shuffle_integration_by_batch(X, batch, seed=1)
    for b in (0, 1):
        assert sorted(out[batch == b, 0]) == sorted(X[batch == b, 0])
    assert sorted(ms.controls.shuffle_integration(X, seed=1)[:, 0]) == sorted(X[:, 0])


def test_no_integration_batch_pads_small_batches():
    X = np.random.default_rng(0).normal(size=(30, 8))
    batch = np.array([0] * 25 + [1] * 5)
    out = ms.controls.no_integration_batch(X, batch, n_comps=10)
    assert out.shape == (30, 10)
    assert np.allclose(out[batch == 1, 4:], 0)


def test_run_controls():
    data = ms.sim.simulate_dataset(n_cells=200, n_dims=5)
    out = ms.controls.run_controls(data.X, data.obs, n_comps=4)
    assert set(out) == set(ms.controls.CONTROL_TYPES)
    assert out["no_integration"].shape == (200, 4)
    assert out["shuffle_integration"].shape == (200, 4)
    assert out["embed_cell_types"].shape == (200, data.obs["cell_type"].nunique())
    assert isinstance(data.obs, pd.DataFrame)


def test_pca_signs_are_deterministic():
    X = np.random.default_rng(0).normal(size=(50, 6))
    emb = ms.controls.pca(X, n_comps=3)
    np.testing.assert_allclose(emb, ms.controls.pca(-X[:, ::-1] * -1, n_comps=3)[:, :3], atol=1e-8)
    loadings = emb / np.linalg.norm(emb, axis=0)
    assert (loadings[np.abs(loadings).argmax(axis=0), range(3)] > 0).all()
