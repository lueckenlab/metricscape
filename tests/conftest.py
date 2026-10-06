import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

import metricscape as ms


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


@pytest.fixture
def scores() -> pd.DataFrame:
    """Simulated benchmark: one real method with an imbalance-sensitive ``ilisi``, plus a positive and negative control."""
    space = ms.sim.SearchSpace({"imbalance": (0, 1)}).sample(30)
    resp = {
        ("good", "ilisi"): lambda s: 0.8 - 0.5 * s["imbalance"],
        ("good", "ari"): lambda s: np.full(len(s), 0.7),
        ("embed_cell_types", "ilisi"): lambda s: np.full(len(s), 0.9),
        ("shuffle_integration", "ilisi"): lambda s: np.full(len(s), 0.1),
        ("embed_cell_types", "ari"): lambda s: np.full(len(s), 0.9),
        ("shuffle_integration", "ari"): lambda s: np.full(len(s), 0.1),
    }
    return ms.sim.simulate_scores(space, resp, noise=0.01)


@pytest.fixture
def long_table() -> pd.DataFrame:
    """Small hand-written score table: 2 datasets x 3 methods x 2 metrics."""
    rows = [
        (d, m, metric, v)
        for d in ["d1", "d2"]
        for m, (a, b) in {"m1": (0.9, 0.2), "m2": (0.5, 0.5), "m3": (0.1, 0.8)}.items()
        for metric, v in [("ari", a), ("ilisi", b)]
    ]
    return pd.DataFrame(rows, columns=list(ms.io.SCORE_COLUMNS))
