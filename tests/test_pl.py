import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import metricscape as ms


def _visible(fig):
    return [ax for ax in fig.axes if ax.get_visible()]


def test_response_grid(scores):
    fig = ms.pl.response_grid(scores, "ilisi", "imbalance", ncols=2)
    assert isinstance(fig, plt.Figure)
    axes = _visible(fig)
    assert len(fig.axes) == 4  # 3 methods on a 2x2 grid
    assert [ax.get_title().split("\n")[0] for ax in axes] == ["embed_cell_types", "good", "shuffle_integration"]
    assert all("$R^2$" in ax.get_title() for ax in axes)
    assert all(len(ax.lines) == 1 for ax in axes)  # regression line
    assert axes[0].get_xlabel() == "imbalance"
    assert axes[0].get_ylabel() == "ilisi"


def test_response_grid_methods_and_too_few_points(scores):
    small = pd.concat([scores, scores.head(2).assign(method_id="tiny", metric_id="ilisi")])
    fig = ms.pl.response_grid(small, "ilisi", "imbalance", methods=["good", "tiny"])
    good, tiny = _visible(fig)
    assert len(fig.axes) == 3
    assert tiny.get_title() == "tiny"
    assert not tiny.lines
    assert len(good.collections[0].get_offsets()) == 30


def test_heatmap(long_table):
    corr = ms.tl.metric_correlation(long_table)
    ax = ms.pl.heatmap(corr, title="corr")
    assert isinstance(ax, plt.Axes)
    assert ax.get_title() == "corr"
    assert [t.get_text() for t in ax.get_xticklabels()] == ["ari", "ilisi"]
    assert [t.get_text() for t in ax.get_yticklabels()] == ["ari", "ilisi"]
    assert ax.images[0].get_clim() == (-1, 1)


def test_control_scatter(scores):
    df = ms.pp.annotate_controls(scores)
    fig = ms.pl.control_scatter(df, "imbalance", metrics=["ari", "ilisi", "ari"], ncols=2)
    axes = _visible(fig)
    assert [ax.get_title() for ax in axes] == ["ari", "ilisi", "ari"]
    assert len(axes[0].lines) == 3  # one regression line per role present
    assert len(fig.legends) == 1
    assert len(ms.pl.control_scatter(df, "imbalance").axes) == 2  # columns capped at the number of metrics


def test_feature_pairs():
    feats = pd.DataFrame({"dataset_id": list("abc"), "size": [1, 2, 3], "gini": [0.3, 0.2, 0.1]})
    fig = ms.pl.feature_pairs(feats)
    assert len(fig.axes) == 4
    assert fig.axes[1].texts[0].get_text() == "-1.00"


def test_umaps():
    adata = ms.sim.simulate_dataset(n_cells=150)
    adata.obsm["X_oracle"] = ms.sim.integrate(adata)
    fig = ms.pl.umaps({"a": adata}, color=["batch", "cell_type", "batch_group"], use_rep=[None, "X_oracle"])
    assert len(fig.axes) >= 6  # 2 rows x 3 columns (plus legends)
    assert {"X_umap", "X_oracle_umap"} <= set(adata.obsm)
    assert fig.axes[0].get_title() == "a · X\nbatch"
    cached = adata.obsm["X_umap"].copy()
    ms.pl.umaps(adata, color="cell_type")  # single dataset and colour; reuses the cached UMAP
    np.testing.assert_array_equal(adata.obsm["X_umap"], cached)
