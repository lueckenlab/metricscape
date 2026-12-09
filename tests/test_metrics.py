from functools import partial

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy import sparse
from sklearn.neighbors import NearestNeighbors

import metricscape as ms


def _reference_nest(X, batch, k):
    """Loop-for-loop port of ``NESTscore()`` from the R package (fixed ``k``)."""
    names = sorted(set(batch))
    glob = np.array([np.mean(batch == b) for b in names])
    uniform = np.full(len(names), 1 / len(names))
    idx = NearestNeighbors(n_neighbors=k + 1).fit(X).kneighbors(X, return_distance=False)
    out = []
    for row in idx:
        env = batch[row[1:]]
        freq = np.array([np.mean(env == b) for b in names])
        p = freq / glob
        p = p / p.sum()
        out.append(-sum(pi * np.log2(pi / qi) for pi, qi in zip(p, uniform, strict=True) if pi != 0))
    return np.array(out)


def _adata(X, batch, **obs):
    return ad.AnnData(
        X=np.asarray(X, float), obs=pd.DataFrame({"batch": batch, **obs}, index=[f"c{i}" for i in range(len(batch))])
    )


def test_matches_r_reference():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 5))
    batch = rng.choice(np.array(["a", "b", "c"]), 200, p=[0.6, 0.3, 0.1])
    adata = _adata(X, batch)
    np.testing.assert_allclose(ms.metrics.nest_score_cells(adata, use_rep="X", k=15), _reference_nest(X, batch, 15))


def test_bounds_and_scaling():
    # two distant clusters, one batch each: every neighbourhood holds a single batch
    X = np.r_[np.zeros((10, 2)), np.full((10, 2), 100.0)] + np.random.default_rng(0).normal(size=(20, 2)) * 0.1
    adata = _adata(X, ["a"] * 10 + ["b"] * 10)
    np.testing.assert_allclose(ms.metrics.nest_score_cells(adata, use_rep=None, k=5), -1.0)
    assert ms.metrics.nest_score(adata, use_rep=None, k=5) == pytest.approx(0.0)
    assert ms.metrics.nest_score(adata, use_rep=None, k=5, scaled=False) == pytest.approx(-1.0)


def test_global_frequency_correction_and_k_cap():
    X = np.random.default_rng(0).normal(size=(8, 2))
    batch = np.array(list("aaaaaabb"))
    adata = _adata(X, batch)
    capped = ms.metrics.nest_score_cells(adata, use_rep=None, k=100)  # k capped at n - 1
    np.testing.assert_allclose(capped, _reference_nest(X, batch, 7))
    # neighbourhoods with the global 3:1 composition score 0 despite the imbalance
    s = ms.metrics.nest_score_cells(_adata(np.zeros((40, 1)), ["a", "a", "a", "b"] * 10), "X", k=39)
    assert s.max() <= 0 and s.min() > -0.01


def test_label_key_ignores_batch_specific_labels():
    rng = np.random.default_rng(0)
    # label "t" in both batches and well mixed; label "u" only in batch a, far away
    X = np.r_[rng.normal(size=(40, 2)), rng.normal(size=(20, 2)) + 50]
    batch = ["a", "b"] * 20 + ["a"] * 20
    label = ["t"] * 40 + ["u"] * 20
    adata = _adata(X, batch, cell_type=label)
    by_label = ms.metrics.nest_score_cells(adata, use_rep="X", k=10, label_key="cell_type")
    assert np.isnan(by_label[40:]).all()
    assert ms.metrics.nest_score(adata, "X", k=10, label_key="cell_type") > ms.metrics.nest_score(adata, "X", k=10)
    single = _adata(X[40:], ["a"] * 20, cell_type=["u"] * 20)
    assert np.isnan(ms.metrics.nest_score(single, "X", label_key="cell_type"))


def test_obsm_sparse_and_key_added():
    rng = np.random.default_rng(0)
    adata = _adata(rng.normal(size=(30, 3)), ["a", "b", "c"] * 10)
    adata.obsm["emb"] = sparse.csr_matrix(adata.X)
    s = ms.metrics.nest_score_cells(adata, use_rep="emb", k=5, key_added="nest")
    np.testing.assert_allclose(adata.obs["nest"], s)
    np.testing.assert_allclose(s, ms.metrics.nest_score_cells(adata, use_rep="X", k=5))


def test_duplicated_points_exclude_self():
    adata = _adata(np.zeros((6, 2)), list("aabbcc"))
    s = ms.metrics.nest_score_cells(adata, use_rep="X", k=5)
    # each cell sees the 5 others: its own batch once, the others twice
    np.testing.assert_allclose(s, s[0])
    assert s[0] < 0


@pytest.mark.parametrize("scale_column", [True, False])
def test_pairwise(scale_column):
    rng = np.random.default_rng(0)
    mixed = _adata(rng.normal(size=(300, 2)), rng.choice(["a", "b", "c"], 300, p=[0.5, 0.3, 0.2]))
    mat = ms.metrics.nest_pairwise(mixed, use_rep="X", k=30, scale_column=scale_column)
    assert list(mat.index) == list(mat.columns) == ["a", "b", "c"]
    np.testing.assert_allclose(mat.sum(axis=1), 1)
    np.testing.assert_allclose(mat.to_numpy(), 1 / 3, atol=0.08)


def test_evaluate_space_integration():
    space = pd.DataFrame({"cell_type_overlap": [1.0, 0.4], "n_cells": 400})
    scores = ms.sim.evaluate_space(
        space,
        {"nest": ms.metrics.nest_score, "nest_label": partial(ms.metrics.nest_score, label_key="cell_type")},
        methods={"oracle": lambda a: a.obsm["X_true"]},
    )
    t = scores.pivot_table(index="cell_type_overlap", columns="metric_id", values="metric_value")
    # label-free NEST penalises the oracle for partial overlap; the label-conditioned variant does not
    assert t.loc[0.4, "nest"] < t.loc[1.0, "nest"] - 0.2
    assert t.loc[0.4, "nest_label"] > 0.8
