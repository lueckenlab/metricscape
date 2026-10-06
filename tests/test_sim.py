import numpy as np
import pandas as pd
import pytest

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
