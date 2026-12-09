import anndata as ad
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

import metricscape as ms


def _r2(adata, use_rep, key):
    """Fraction of embedding variance explained by ``adata.obs[key]``."""
    X = adata.obsm[use_rep]
    X = np.asarray(X.toarray() if sparse.issparse(X) else X, dtype=float)
    groups = adata.obs[key].to_numpy()
    total = ((X - X.mean(0)) ** 2).sum()
    within = sum(((X[groups == g] - X[groups == g].mean(0)) ** 2).sum() for g in np.unique(groups))
    return 1 - within / total


#: A bio metric (label variance explained) and a batch metric (1 - batch variance explained).
METRICS = {
    "label_r2": lambda adata, use_rep: _r2(adata, use_rep, "cell_type"),
    "batch_r2": lambda adata, use_rep: 1 - _r2(adata, use_rep, "batch"),
}
TYPES = {"label_r2": "bio", "batch_r2": "batch"}


def _graded_frame(curves, datasets=("d1",), levels=np.linspace(0, 1, 5)):
    return pd.DataFrame(
        [
            {"dataset_id": d, "metric_id": m, "quality_type": a, "true_quality": q, "metric_value": f(q)}
            for d in datasets
            for (m, a), f in curves.items()
            for q in levels
        ]
    )


@pytest.fixture
def graded() -> pd.DataFrame:
    """``ari`` follows bio quality and ignores batch; ``ilisi`` follows batch quality but rewards shuffled cells."""
    return _graded_frame(
        {
            ("ari", "bio"): lambda q: 0.1 + 0.8 * q,
            ("ari", "batch"): lambda q: 0.8,
            ("ilisi", "batch"): lambda q: 0.1 + 0.8 * q,
            ("ilisi", "bio"): lambda q: 0.9 - 0.3 * q,
        },
        datasets=("d1", "d2"),
    )


# --- sim -------------------------------------------------------------------------------------


def test_partial_shuffle_is_nested_permutation():
    adata = ms.sim.simulate_dataset(n_cells=300)
    X = adata.obsm["X_emb"]
    full = ms.sim.partial_shuffle(adata, 1.0)
    np.testing.assert_allclose(np.sort(full, axis=0), np.sort(X, axis=0))  # positions are permuted, not created
    moved = [~np.isclose(ms.sim.partial_shuffle(adata, f), X).all(axis=1) for f in (0.2, 0.6)]
    # cells moved at 20% are also moved at 60%, unless the permutation returns them to their own position
    assert (moved[0] & ~moved[1]).mean() < 0.01
    assert ms.sim.partial_shuffle(adata, 0.5, use_rep=None).shape == adata.shape
    with pytest.raises(ValueError, match="fraction"):
        ms.sim.partial_shuffle(adata, 1.5)


def test_graded_integrations_methods():
    adata = ms.sim.simulate_dataset(n_cells=200, batch_removal=0)
    graded = ms.sim.graded_integrations(levels=(0, 1))
    assert graded.index.tolist() == ["batch_quality_0", "batch_quality_1", "bio_quality_0", "bio_quality_1"]
    run = graded["method"]
    perfect = ms.sim.simulate_dataset(n_cells=200, batch_removal=1).obsm["X_emb"]
    np.testing.assert_allclose(run["batch_quality_0"](adata), adata.obsm["X_emb"], atol=1e-5)
    np.testing.assert_allclose(run["batch_quality_1"](adata), perfect, atol=1e-5)
    np.testing.assert_allclose(run["bio_quality_1"](adata), perfect, atol=1e-5)
    # the worst bio integration keeps the positions of the perfect one, but not which cell sits where
    worst = run["bio_quality_0"](adata)
    np.testing.assert_allclose(np.sort(worst, axis=0), np.sort(perfect, axis=0), atol=1e-5)
    assert ms.sim.graded_integrations(quality_types=["bio"])["quality_type"].unique().tolist() == ["bio"]
    with pytest.raises(ValueError, match="Unknown quality types"):
        ms.sim.graded_integrations(quality_types=["structure"])


@pytest.mark.parametrize("level", [0.25, 0.5, 0.75])
def test_graded_batch_correction_matches_simulated_knob(level):
    """Graded batch correction of a perturbed dataset equals the knob setting on the same cells."""
    unintegrated = ms.sim.subsample_batches(ms.sim.simulate_dataset(n_cells=300, batch_removal=0), imbalance=0.4)
    run = ms.sim.graded_integrations(levels=[level], quality_types=["batch"])["method"].iloc[0]
    expected = ms.sim.simulate_dataset(n_cells=300, batch_removal=level)[unintegrated.obs_names].obsm["X_emb"]
    np.testing.assert_allclose(run(unintegrated), expected, atol=1e-5)


def test_evaluate_graded_integrations_needs_unintegrated_simulation():
    adata = ms.sim.simulate_dataset(n_cells=200, batch_removal=0)
    real = ad.AnnData(adata.X.copy(), obs=adata.obs.copy(), obsm={"X_pca": adata.obsm["X_emb"].copy()})
    with pytest.raises(ValueError, match="parts of a simulated embedding"):
        ms.sim.evaluate_graded_integrations({"real": real}, METRICS)
    integrated = ms.sim.simulate_dataset(n_cells=200, batch_removal=0.5)
    with pytest.raises(ValueError, match="batch_removal=0.5"):
        ms.sim.evaluate_graded_integrations({"integrated": integrated}, METRICS)
    out = ms.sim.evaluate_graded_integrations(
        {"real": real}, METRICS, quality_types=["bio"], use_rep="X_pca", levels=(0, 0.5, 1)
    )
    assert set(out["quality_type"]) == {"bio"}
    assert len(out) == 3 * len(METRICS)
    assert "X_bio_quality_0.5" in real.obsm


# --- tl --------------------------------------------------------------------------------------


def test_quality_response_aggregates_datasets():
    df = _graded_frame({("m", "bio"): lambda q: q}, datasets=("d1", "d2"))
    df.loc[(df["dataset_id"] == "d2"), "metric_value"] = [0.0, 0.5, 0.5, 0.4, 1.0]
    out = ms.tl.quality_response(df).iloc[0]
    assert out["n_datasets"] == 2
    assert out["rho"] < 1 and out["rho_min"] < out["rho"]
    assert out["monotonicity"] == pytest.approx((1 + (1 + 0.5 + 0 + 1) / 4) / 2)  # tie counts half
    assert out["dynamic_range"] == pytest.approx(1)


def test_quality_response_skips_short_curves():
    df = _graded_frame({("m", "bio"): lambda q: q}, levels=(0, 1))
    assert ms.tl.quality_response(df).empty
    assert len(ms.tl.quality_response(df, min_levels=2)) == 1


def test_metric_validity_controls_only(scores):
    validity = ms.tl.metric_validity(scores, covariates=["imbalance"])
    assert validity.loc["ari", "reference_control"] == "negative"
    assert validity.loc["ari", "control_separation"] == 1
    # no baseline control: the batch metric's separation is not evaluated
    assert np.isnan(validity.loc["ilisi", "control_separation"])
    # only the real method's ilisi drifts, the controls are flat
    assert (validity["control_drift"] < 0.05).all()
    assert validity["verdict"].tolist() == ["pass", "pass"]
    assert validity["n_checks"].tolist() == [2, 1]
    assert np.isnan(validity["quality_correlation"]).all()


def test_metric_validity_flags_drift_and_off_target_effect(scores, graded):
    drifting = scores.copy()
    pos = (drifting["method_id"] == "embed_cell_types") & (drifting["metric_id"] == "ilisi")
    drifting.loc[pos, "metric_value"] -= 0.5 * drifting.loc[pos, "imbalance"]
    validity = ms.tl.metric_validity(drifting, covariates=["imbalance"], graded=graded)
    assert validity.loc["ilisi", "drift_source"] == "imbalance (embed_cell_types)"
    assert validity.loc["ilisi", "control_drift"] == pytest.approx(0.5, abs=0.1)
    assert validity.loc["ilisi", "off_target_effect"] == pytest.approx(-0.3)
    assert validity.loc["ilisi", "failed"] == "control_drift, off_target_effect"
    assert validity.loc["ari", "failed"] == ""
    assert validity["verdict"].tolist() == ["pass", "fail"]


def test_metric_validity_options(scores, graded):
    validity = ms.tl.metric_validity(scores, graded=graded, reference_controls={"batch": "negative"})
    assert validity.loc["ilisi", "reference_control"] == "negative"
    assert validity.loc["ilisi", "control_separation"] == 1
    strict = ms.tl.metric_validity(scores, graded=graded, thresholds={"dynamic_range": 0.9})
    assert strict.loc["ari", "failed"] == "dynamic_range"
    with pytest.raises(ValueError, match="Unknown checks"):
        ms.tl.metric_validity(scores, thresholds={"speed": 1})
    no_axes = ms.tl.metric_validity(scores, graded=graded, quality_types={})
    assert no_axes["quality_correlation"].isna().all()


def test_metric_validity_not_tested_and_redundancy(long_table):
    extra = long_table[long_table["metric_id"] == "ari"].assign(metric_id="my_metric")
    validity = ms.tl.metric_validity(pd.concat([long_table, extra]))
    assert validity.loc["my_metric", "metric_type"] == "other"
    assert (validity["verdict"] == "not tested").all()  # no controls, covariates or graded integrations
    assert validity.loc["my_metric", "most_similar"] == "ari"
    assert validity.loc["my_metric", "max_corr"] == pytest.approx(1)


def test_validity_checks_marks_missing(scores):
    passes = ms.tl.validity_checks(ms.tl.metric_validity(scores))
    assert list(passes.columns) == list(ms.tl.VALIDITY_CRITERIA)
    assert passes.loc["ari", "control_separation"]
    assert passes.loc["ilisi", "control_separation"] is pd.NA


def test_metric_validity_end_to_end():
    """On partially overlapping batches, a variance-based batch metric rewards shuffling cells."""
    space = ms.sim.SearchSpace({"imbalance": (0, 0.6)}).sample(4)
    datasets = {
        f"sim_{i}": ms.sim.subsample_batches(
            ms.sim.restrict_cell_types(
                ms.sim.simulate_dataset(
                    n_cells=800, n_batches=4, batch_removal=0, cell_type_proportions=[0.2] * 5, seed=i
                ),
                cell_type_overlap=0.5,
            ),
            imbalance=p.imbalance,
        )
        for i, p in space.reset_index(drop=True).iterrows()
    }
    graded = ms.sim.evaluate_graded_integrations(datasets, METRICS)
    scores = ms.sim.evaluate_datasets(datasets, METRICS, ms.sim.control_methods())
    validity = ms.MetricExplorer(scores, metric_types=TYPES).metric_validity(graded=graded)
    assert validity.loc["label_r2", "quality_correlation"] == pytest.approx(1)
    assert validity.loc["label_r2", "verdict"] == "pass"
    # the simulated batch effect is as large as the cell-type separation, so removing it does raise the metric
    # (the curve flattens near perfect batch removal, so neighbouring levels can swap on some platforms)
    assert validity.loc["batch_r2", "quality_correlation"] > 0.9
    # but batch variance also follows cell-type composition: shuffling cells inflates the metric, and with
    # batch-specific cell types even the perfect label embedding looks no better than no integration
    assert validity.loc["batch_r2", "off_target_effect"] < -0.1
    assert validity.loc["batch_r2", "control_separation"] <= 0.5
    assert validity.loc["batch_r2", "failed"] == "control_separation, off_target_effect"


# --- explorer and plots ----------------------------------------------------------------------


def test_explorer_metric_validity(scores, graded):
    ex = ms.MetricExplorer(scores)
    pd.testing.assert_frame_equal(
        ex.metric_validity("imbalance", graded), ms.tl.metric_validity(ex.data, ["imbalance"], graded)
    )


def test_plot_quality_response(graded):
    fig = ms.pl.quality_response(graded, ncols=1)
    axes = [ax for ax in fig.axes if ax.get_visible()]
    assert [ax.get_title() for ax in axes] == ["ari", "ilisi"]
    assert len(axes[0].lines) == 2  # one curve per quality type
    assert len(fig.legends) == 1


def test_plot_metric_validity(scores, graded):
    validity = ms.tl.metric_validity(scores, ["imbalance"], graded)
    ax = ms.pl.metric_validity(validity)
    assert isinstance(ax, plt.Axes)
    assert [t.get_text() for t in ax.get_yticklabels()] == ["ari", "ilisi"]
    assert [t.get_text() for t in ax.get_xticklabels()] == [c.replace("_", " ") for c in ms.tl.VALIDITY_CRITERIA]
    texts = [t.get_text() for t in ax.texts]
    assert "pass" in texts and "–" in texts  # verdicts and the untested ilisi control separation
