import matplotlib.pyplot as plt
import pandas as pd
import pytest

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


def test_floor_curve(tiny_graph, structured_set):
    df = ms.genesets.size_matched_floor(
        tiny_graph,
        sizes=(3, 6),
        gene_sets={"structured": structured_set},
        n_random=4,
        n_subsets=3,
        score_method="mean",
        seed=0,
    )
    ax = ms.pl.floor_curve(df)
    assert ax.get_xlabel() == "number of genes in set"
    assert any(t.get_text() == "structured" for t in ax.get_legend().get_texts())


def test_floor_curve_draws_query_spread(tiny_graph, structured_set):
    """The query sets get a variability band, not just a mean line."""
    df = ms.genesets.size_matched_floor(
        tiny_graph,
        sizes=(4,),
        gene_sets={"structured": structured_set},
        n_random=4,
        n_subsets=8,
        score_method="mean",
        seed=0,
    )
    n_before = len(ms.pl.floor_curve(df).collections)
    flat = df.copy()
    flat.loc[flat["kind"] == "query", "value"] = 0.5  # no spread -> no band
    assert n_before > len(ms.pl.floor_curve(flat).collections)


def test_floor_curve_pairs_matched_controls_per_set(tiny_graph, structured_set):
    """With matched controls, each set is paired with its own band instead of a pooled one."""
    df = ms.genesets.size_matched_floor(
        tiny_graph,
        sizes=(4, 8),
        gene_sets={"structured": structured_set},
        n_random=5,
        n_subsets=6,
        score_method="mean",
        match=True,
        seed=0,
    )
    assert set(df.loc[df["kind"] == "control", "gene_set"]) == {"random:structured"}
    labels = [t.get_text() for t in ms.pl.floor_curve(df).get_legend().get_texts()]
    assert "structured" in labels
    assert "its matched controls" in labels


def test_covariate_association_plot(scored):
    df = ms.genesets.covariate_association(scored, covariate_key="batch", partition_key="cell_type")
    ax = ms.pl.covariate_association(df, statistic="nmi")
    assert ax.get_xlabel().startswith("NMI")
    assert [t.get_text() for t in ax.get_yticklabels()] == ["clean", "dispersion", "batchy"]


def test_covariate_association_plot_unknown_statistic(scored):
    df = ms.genesets.covariate_association(scored, covariate_key="batch", statistics=["nmi"])
    with pytest.raises(ValueError, match="not in table"):
        ms.pl.covariate_association(df, statistic="auc")
