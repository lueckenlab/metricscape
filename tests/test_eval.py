from functools import partial

import numpy as np
import pytest

import metricscape as ms

KINDS = {"batch": ms.eval.toy_batch_mixing, "bio": ms.eval.toy_label_purity}


def mean_coordinate(adata, use_rep):
    """A deliberately bad metric: depends on where the embedding sits, not on its structure."""
    return float(np.asarray(adata.obsm[use_rep]).mean())


@pytest.mark.parametrize("criterion", list(ms.eval.CHECKS))
@pytest.mark.parametrize("kind", ["batch", "bio"])
def test_every_check_returns_a_result(criterion, kind):
    fn = ms.eval.CHECKS[criterion]
    metric = KINDS[kind]
    if criterion == "hyperparameters":
        res = fn(lambda k: partial(metric, k=k), [5, 30], kind, sim_params={"n_cells": 300})
    else:
        res = fn(metric, kind, sim_params={"n_cells": 300, "n_batches": 3})
    assert res.criterion == criterion
    assert res.passed in (True, False, None)
    row = res.to_dict()
    assert {"criterion", "passed", "violation", "version"} <= set(row)
    if res.passed is False and res.version != "descriptive":
        assert res.counterexample is not None and res.counterexample["text"]
    if res.passed is None:
        assert np.isnan(res.violation)


def test_counterexample_for_a_bad_metric():
    res = ms.eval.is_isometry_invariant(mean_coordinate, "bio")
    assert res.passed is False
    assert res.violation > 1
    ce = res.counterexample
    assert {"text", "scores", "datasets"} <= set(ce)
    assert ce["datasets"]  # the data needed to reproduce the failure


def test_known_properties_of_toy_metrics():
    assert ms.eval.is_scale_invariant(ms.eval.toy_label_purity, "bio").passed
    assert ms.eval.is_monotonic(ms.eval.toy_batch_mixing, "batch").passed
    # purity rewards splitting nothing but punishes random label clones
    assert not ms.eval.is_independent_of_label_clones(ms.eval.toy_label_purity, "bio").passed
    # kNN mixing cannot reach its maximum when batches differ in size
    assert not ms.eval.is_symmetric(ms.eval.toy_batch_mixing, "batch").passed


def test_parameter_free_metrics_are_hyperparameter_robust():
    res = ms.eval.is_hyperparameter_robust(None, (), "bio")
    assert res.passed and res.violation == 0


def test_keep_data_false_drops_datasets():
    res = ms.eval.is_isometry_invariant(mean_coordinate, "bio", keep_data=False)
    assert res.passed is False
    assert not res.counterexample.get("datasets")


def test_run_checks_and_summarize():
    results, examples = ms.eval.run_checks(
        {"mean": mean_coordinate, "purity": ms.eval.toy_label_purity},
        {"mean": "bio", "purity": "bio"},
        checks=["isometry", "scale", "label_clones"],
        n_sims=2,
    )
    assert len(results) == 2 * 2 * 3
    assert {"n_cells", "n_batches", "batch_imbalance", "noise", "batch_effect"} <= set(results.columns)
    assert ("mean", "isometry") in examples
    summary = ms.eval.summarize(results).set_index(["metric", "criterion"])
    assert summary.loc[("mean", "isometry"), "failure_rate"] == 1
    assert summary.loc[("purity", "scale"), "failure_rate"] == 0


def test_run_checks_records_errors():
    def broken(adata, use_rep):
        raise ValueError("boom")

    with pytest.raises(ValueError, match="boom"):
        ms.eval.run_checks({"b": broken}, {"b": "bio"}, checks=["scale"], n_sims=1)
    results, _ = ms.eval.run_checks({"b": broken}, {"b": "bio"}, checks=["scale"], n_sims=1, on_error="record")
    assert "boom" in results.loc[0, "error"]
    assert ms.eval.summarize(results).empty


def test_bio_versions_of_batch_axioms():
    # a metric that reads only the embedding and the cell types: IIA holds exactly (proof B)
    res = ms.eval.is_iia(ms.eval.toy_label_purity, "bio", sim_params={"n_cells": 300})
    assert res.passed and res.violation_strong < 1e-6
    # shuffled labels: purity is at chance level for every embedding, so all tie
    assert ms.eval.is_symmetric(ms.eval.toy_label_purity, "bio", sim_params={"n_cells": 300}).passed
    # moving whole mixed clusters keeps local batch mixing
    res = ms.eval.is_sensitive_to_global_structure(ms.eval.toy_batch_mixing, "batch", sim_params={"n_cells": 300})
    assert res.version == "strong" and res.passed


def test_diverse_candidates_and_dimension_levels():
    adata = ms.sim.simulate_dataset(n_cells=200, n_batches=3)
    cands = ms.eval.diverse_candidates(adata)
    assert len(cands) == 9 and all(v.shape == adata.shape for v in cands.values())
    res = ms.eval.is_dimension_robust(ms.eval.toy_batch_mixing, sim_params={"n_cells": 300}, extra_dims=(5, 20))
    assert set(res.scores["scenario"]) == {"before", "+5 dims", "+20 dims"}
