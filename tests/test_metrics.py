import numpy as np
import pytest

import metricscape as ms


def test_morans_i_matches_scanpy(tiny_graph):
    import scanpy as sc

    values = np.asarray(tiny_graph.obs["structured"].values, dtype=float)
    direct = float(sc.metrics.morans_i(tiny_graph.obsp["connectivities"], vals=values))
    assert ms.metrics.morans_i(tiny_graph, "structured", clip_negative=False) == pytest.approx(direct)


def test_morans_i_clip_is_the_workflow_default(tiny_graph):
    values = -np.asarray(tiny_graph.obs["structured"].values, dtype=float)
    assert ms.metrics.morans_i(tiny_graph, values, clip_negative=True) >= 0
    unclipped = ms.metrics.morans_i(tiny_graph, values, clip_negative=False)
    assert unclipped <= ms.metrics.morans_i(tiny_graph, values, clip_negative=True)


def test_morans_i_structured_above_noise(tiny_graph):
    structured = ms.metrics.morans_i(tiny_graph, "structured")
    noise = ms.metrics.morans_i(tiny_graph, "noise")
    assert structured > noise


def test_graph_coverage_reports_isolated_cells(tiny_graph):
    cov = ms.metrics.graph_coverage(tiny_graph)
    assert cov["n_cells"] == tiny_graph.n_obs
    assert cov["frac_isolated"] == 0.0
    assert cov["mean_degree"] > 0


def test_get_metric_unknown():
    with pytest.raises(KeyError, match="Unknown metric"):
        ms.metrics.get_metric("not_a_metric")


def test_pooled_batch_statistics_partition_and_validation():
    rng = np.random.default_rng(0)
    batch = rng.choice(["b1", "b2"], 300)
    score = rng.normal(size=300) + (batch == "b2") * 2.0
    partition = rng.choice(["T", "B", "rare"], 300, p=[0.48, 0.48, 0.04])
    values, n_cells, n_parts = ms.metrics.pooled_batch_statistics(score, batch, partition, min_cells=20)
    assert set(values) == set(ms.metrics.BATCH_STATISTICS)
    assert n_parts == 2, "the rare level falls below min_cells"
    assert n_cells == (partition != "rare").sum()
    assert values["auc"] > 0.8
    with pytest.raises(ValueError, match="Unknown batch statistics"):
        ms.metrics.pooled_batch_statistics(score, batch, statistics=["not_a_stat"])


def test_batch_nmi_is_zero_for_unrelated_labels():
    rng = np.random.default_rng(1)
    assert ms.metrics.batch_nmi(rng.normal(size=500), rng.choice(["a", "b"], 500), seed=0) < 0.02
