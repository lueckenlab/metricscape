import numpy as np
import pandas as pd
import pytest

import metricscape as ms


def knn_mixing(emb, obs, k=15):
    """Toy batch-mixing metric: mean fraction of k nearest neighbours from another batch."""
    d = ((emb[:, None] - emb[None]) ** 2).sum(-1)
    np.fill_diagonal(d, np.inf)
    nn = np.argsort(d, axis=1)[:, :k]
    b = obs["batch"].to_numpy()
    return float((b[nn] != b[:, None]).mean())


@pytest.mark.parametrize("target", [0.0, 0.3, 0.6])
def test_batch_sizes_reach_gini(target):
    sizes = ms.sim.batch_sizes(10_000, 5, target)
    assert sizes.sum() == 10_000
    assert abs(ms.pp.gini(sizes) - target) < 0.02


def test_simulate_dataset_structure():
    data = ms.sim.simulate_dataset(
        n_cells=600, n_batches=4.0, n_cell_types=6, n_subtypes=2, n_groups=2, cell_type_overlap=0.5
    )
    assert data.X.shape == (600, 10)
    per_batch = data.obs.groupby("batch", observed=True)["cell_type"].nunique()
    assert (per_batch == 3).all()
    assert ms.pp.nesting(data.obs, "batch_group", "batch") == "1:n"
    assert data.obs["cell_type_fine"].nunique() > data.obs["cell_type"].nunique()
    np.testing.assert_allclose(ms.sim.integrate(data), data.X_true)
    np.testing.assert_allclose(ms.sim.integrate(data, strength=0), data.X)


def test_nested_only_integration_keeps_group_effect():
    data = ms.sim.simulate_dataset(n_cells=400, n_groups=2, group_effect=10, batch_effect=1, seed=3)
    emb = ms.sim.integrate(data, nested_only=True)
    g = data.obs["batch_group"].to_numpy()
    resid = emb - data.X_true
    assert np.allclose(resid[g == "group_0"].std(axis=0), 0, atol=1e-8)
    assert np.linalg.norm(resid[g == "group_0"].mean(0) - resid[g == "group_1"].mean(0)) > 1


def test_overcorrect_and_islands():
    data = ms.sim.simulate_dataset(n_cells=300)
    labels = data.obs["cell_type"].to_numpy()
    collapsed = ms.sim.overcorrect(data.X_true, labels, strength=1)
    assert np.allclose(collapsed[labels == "ct_0"].std(axis=0), 0)
    islands = ms.sim.drift_islands(data.X_true, labels)
    idx = labels == "ct_1"
    np.testing.assert_allclose(
        islands[idx] - islands[idx].mean(0), data.X_true[idx] - data.X_true[idx].mean(0), atol=1e-10
    )


def test_perturbations():
    obs = pd.DataFrame({"batch": ["a"] * 500 + ["b"] * 300 + ["c"] * 200, "ct": list("xyz") * 333 + ["x"]})
    keep = ms.sim.subsample_batches(obs["batch"], 0.4)
    assert abs(ms.pp.gini(obs["batch"].iloc[keep].value_counts()) - 0.4) < 0.03
    restricted = obs.iloc[ms.sim.restrict_cell_types(obs["batch"], obs["ct"], 0.34)]
    assert (restricted.groupby("batch")["ct"].nunique() <= 2).all()
    assert set(restricted["ct"]) == {"x", "y", "z"}
    pb = ms.sim.pseudo_batches(100, 4)
    assert pd.Series(pb).value_counts().tolist() == [25, 25, 25, 25]
    assert ms.sim.coarsen_labels(["x", "y"], {"x": "xy", "y": "xy"}).tolist() == ["xy", "xy"]
    assert set(ms.sim.subset_by(obs, "batch", min_cells=250)) == {"a", "b"}


def test_evaluate_space_feeds_explorer():
    space = ms.sim.SearchSpace({"batch_effect": (0, 8)}).grid(3)
    scores = ms.sim.evaluate_space(space.assign(n_cells=150, n_dims=5), {"mixing": knn_mixing})
    assert {"oracle", "unintegrated", "embed_cell_types", "shuffle_integration"} <= set(scores["method_id"])
    ex = ms.MetricExplorer(scores)
    order = ex.control_ordering()
    assert order.loc["mixing", "negative"] > order.loc["mixing", "baseline"]
    unint = scores[scores["method_id"] == "unintegrated"].sort_values("batch_effect")["metric_value"].to_numpy()
    oracle = scores[scores["method_id"] == "oracle"].sort_values("batch_effect")["metric_value"].to_numpy()
    assert unint[-1] < oracle[-1]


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


def test_simulated_data_repr_and_params():
    data = ms.sim.simulate_dataset(n_cells=50, n_dims=3)
    assert (
        repr(data) == "SimulatedData(n_cells=50, n_dims=3, obs=['batch', 'batch_group', 'cell_type', 'cell_type_fine'])"
    )
    assert data.params["n_cells"] == 50
    assert ms.sim.SimulatedData(data.X, data.obs, data.batch_shift).params == {}
