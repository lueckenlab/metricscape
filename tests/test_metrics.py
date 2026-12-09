import warnings

import numpy as np
import pytest

import metricscape as ms

pytest.importorskip("scib_metrics")


@pytest.fixture(scope="module")
def scored():
    adata = ms.sim.simulate_dataset(n_cells=300, batch_effect=4, seed=1)
    adata.obsm["X_oracle"] = ms.sim.integrate(adata)
    adata.obsm["X_unintegrated"] = np.asarray(adata.X)
    ms.controls.embed_cell_types(adata)  # sparse embedding
    funcs = ms.metrics.scib_metrics(n_neighbors=30)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # sBEE on duplicated points (one-hot embedding)
        return {
            rep: {m: f(adata, rep) for m, f in funcs.items()}
            for rep in ["X_oracle", "X_unintegrated", "X_embed_cell_types"]
        }


def test_all_metrics_score_in_unit_range(scored):
    for scores in scored.values():
        assert set(scores) == set(ms.metrics.METRICS)
        assert all(-1e-6 <= v <= 1 + 1e-6 for v in scores.values())


def test_batch_metrics_separate_oracle_from_unintegrated(scored):
    for metric in ["ilisi", "kbet", "bras", "sbee", "pcr"]:
        assert scored["X_oracle"][metric] > scored["X_unintegrated"][metric] + 0.3, metric


def test_metric_types_are_annotated():
    types = ms.pp.DEFAULT_METRIC_TYPES
    assert {types[m] for m in ["ilisi", "kbet", "asw_batch", "bras", "sbee", "pcr", "graph_connectivity"]} == {"batch"}
    assert {types[m] for m in ["clisi", "asw_label", "isolated_label_asw", "ari", "nmi"]} == {"bio"}


def test_subset_and_unknown():
    assert list(ms.metrics.scib_metrics(["ari", "nmi"])) == ["ari", "nmi"]
    with pytest.raises(ValueError, match="Unknown metrics"):
        ms.metrics.scib_metrics(["foo"])
    assert ms.metrics._first((0.5, None)) == 0.5 and ms.metrics._first(0.5) == 0.5
