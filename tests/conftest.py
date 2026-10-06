import numpy as np
import pandas as pd
import pytest

import metricscape as ms


@pytest.fixture
def scores() -> pd.DataFrame:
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
