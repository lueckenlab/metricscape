import numpy as np
import pandas as pd
import pytest

import metricscape as ms


def test_covariate_association_separates_clean_from_batchy(scored):
    out = ms.genesets.covariate_association(scored, covariate_key="batch", partition_key="cell_type")
    nmi = out.query("statistic == 'nmi'").set_index("gene_set")["value"]
    assert nmi["batchy"] > 0.1
    assert nmi["clean"] < 0.05
    assert set(out["statistic"]) == set(ms.metrics.ASSOCIATION_STATISTICS)


def test_covariate_association_nmi_sees_dispersion_where_r2_and_auc_do_not(scored):
    """A batch difference in spread but not in mean is invisible to location statistics."""
    out = ms.genesets.covariate_association(
        scored, covariate_key="batch", partition_key="cell_type", n_permutations=10
    ).set_index(["gene_set", "statistic"])["value"]
    assert out[("dispersion", "r2")] < 0.05
    assert out[("dispersion", "auc")] < 0.56
    assert out[("dispersion", "nmi")] > out[("dispersion", "r2")]


def test_covariate_association_partition_removes_composition_artefact(composition):
    pooled = ms.genesets.covariate_association(
        composition, covariate_key="batch", partition_key=None, statistics=["nmi"]
    ).set_index("gene_set")["value"]
    conditioned = ms.genesets.covariate_association(
        composition, covariate_key="batch", partition_key="cell_type", statistics=["nmi"]
    ).set_index("gene_set")["value"]
    assert pooled["composition_only"] > conditioned["composition_only"]
    assert conditioned["composition_only"] < 0.02


def test_covariate_association_missing_score_key(scored):
    with pytest.raises(KeyError, match="Score columns not found"):
        ms.genesets.covariate_association(scored, covariate_key="batch", score_keys=["gene_score:absent"])


def test_size_matched_floor_rises_with_set_size(tiny_graph):
    df = ms.genesets.size_matched_floor(tiny_graph, sizes=(2, 20), n_random=6, score_method="mean", match=False, seed=0)
    assert set(df["kind"]) == {"control"}
    means = df.groupby("n_genes")["value"].mean()
    assert means.loc[20] > means.loc[2], "averaging more genes should raise the floor"


def test_size_matched_floor_with_query_sets(tiny_graph, structured_set):
    df = ms.genesets.size_matched_floor(
        tiny_graph,
        sizes=(3, 6),
        gene_sets={"structured": structured_set},
        n_random=5,
        n_subsets=4,
        score_method="mean",
        seed=0,
    )
    assert set(df["kind"]) == {"control", "query"}
    assert set(df.loc[df["kind"] == "control", "gene_set"]) == {"random"}  # pooled baseline by default
    assert df["value"].notna().all()


def test_floor_gap_percentile(tiny_graph, structured_set):
    df = ms.genesets.size_matched_floor(
        tiny_graph,
        sizes=(3, 6),
        gene_sets={"structured": structured_set},
        n_random=8,
        n_subsets=4,
        score_method="mean",
        seed=0,
    )
    gap = ms.genesets.floor_gap(df)
    assert list(gap["gene_set"].unique()) == ["structured"]
    assert gap["percentile"].between(0, 1).all()
    assert (gap["n_control"] == 8).all()
    # the structured set is built to carry the graph's own structure
    assert (gap["value"] > gap["control_mean"]).all()


def test_floor_gap_degenerate_controls_give_nan_z():
    """Numerically identical controls must not produce an astronomically large z."""
    df = pd.DataFrame(
        [{"gene_set": "random", "kind": "control", "n_genes": 5, "draw": i, "value": 0.9} for i in range(10)]
        + [{"gene_set": "s", "kind": "query", "n_genes": 5, "draw": 0, "value": 0.95}]
    )
    gap = ms.genesets.floor_gap(df)
    assert np.isnan(gap.loc[0, "z"])
    assert gap.loc[0, "percentile"] == 1.0
    assert gap.loc[0, "n_control"] == 10


def test_covariate_association_nan_score_is_not_silently_zero(scored):
    scored.obs["gene_score:broken"] = np.nan
    out = ms.genesets.covariate_association(
        scored, covariate_key="batch", partition_key="cell_type", score_keys=["gene_score:broken"]
    )
    assert out["value"].isna().all()
    assert (out["n_partitions"] == 0).all()


def test_size_matched_floor_honours_layer(tiny_graph, structured_set):
    """A layer that differs from ``X`` must change the scores, for both score methods.

    The layer shuffles cells rather than negating values: Moran's I is invariant under ``z -> -z``,
    so a sign flip would be indistinguishable from ``X`` however the layer is handled.
    """
    rng = np.random.default_rng(0)
    tiny_graph.layers["shuffled"] = np.asarray(tiny_graph.X)[rng.permutation(tiny_graph.n_obs)]
    kwargs = {
        "sizes": (5,),
        "gene_sets": {"structured": structured_set},
        "n_random": 3,
        "n_subsets": 3,
        "seed": 0,
        "ctrl_size": 5,
        "score_kwargs": {"n_bins": 4},
    }
    for method in ("mean", "score_genes"):
        on_x = ms.genesets.size_matched_floor(tiny_graph, score_method=method, **kwargs)
        on_layer = ms.genesets.size_matched_floor(tiny_graph, score_method=method, layer="shuffled", **kwargs)
        query_x = on_x.query("kind == 'query'")["value"].to_numpy()
        query_layer = on_layer.query("kind == 'query'")["value"].to_numpy()
        assert np.isfinite(query_x).all(), f"scoring produced no values for score_method={method!r}"
        assert np.isfinite(query_layer).all(), f"scoring produced no values for score_method={method!r}"
        assert not np.allclose(query_x, query_layer), f"layer ignored for score_method={method!r}"


def test_size_matched_floor_sizes_are_capped_by_the_largest_set(tiny_graph, structured_set):
    """Query rows stop at a set's own length, and controls stop at the largest set."""
    df = ms.genesets.size_matched_floor(
        tiny_graph,
        sizes=(5, 10, 20),
        gene_sets={"structured": structured_set},  # 10 genes
        n_random=3,
        n_subsets=3,
        score_method="mean",
        seed=0,
    )
    query_sizes = sorted(df.loc[df["kind"] == "query", "n_genes"].unique())
    control_sizes = sorted(df.loc[df["kind"] == "control", "n_genes"].unique())
    assert query_sizes == [5, 10]
    assert control_sizes == [5, 10]  # 20 dropped: larger than any gene set


def test_size_matched_floor_rejects_sizes_above_every_set(tiny_graph, structured_set):
    with pytest.raises(ValueError, match="largest gene set"):
        ms.genesets.size_matched_floor(
            tiny_graph, sizes=(50,), gene_sets={"structured": structured_set}, score_method="mean"
        )


def test_geneset_evaluation_reuses_control_draws(tiny_graph, structured_set):
    """Asking for more draws extends the cache instead of rescoring from scratch."""
    ev = ms.genesets.GeneSetEvaluation(tiny_graph, {"structured": structured_set}, score_method="mean", seed=0)
    first = ev.control_scores(size=5, n=4)
    second = ev.control_scores(size=5, n=7)
    assert len(first) == 4 and len(second) == 7
    assert all(a is b for a, b in zip(first, second[:4], strict=True))  # same objects, not recomputed
    assert ev.control_genes(5, 7)[:4] == ev.control_genes(5, 4)


def test_geneset_evaluation_covariate_association_has_controls(tiny_graph, structured_set):
    ev = ms.genesets.GeneSetEvaluation(tiny_graph, {"structured": structured_set}, score_method="mean", seed=0)
    out = ev.covariate_association(covariate_key="group", n_random=5, statistics=["nmi"])
    assert set(out["kind"]) == {"query", "control"}
    assert (out.loc[out["kind"] == "control", "gene_set"] == "random").all()
    assert out.loc[out["kind"] == "control", "n_genes"].unique().tolist() == [len(structured_set)]
    assert out.loc[out["kind"] == "control", "draw"].nunique() == 5


def test_geneset_evaluation_floor_reuses_covariate_association_controls(tiny_graph, structured_set):
    ev = ms.genesets.GeneSetEvaluation(tiny_graph, {"structured": structured_set}, score_method="mean", seed=0)
    ev.covariate_association(covariate_key="group", n_random=5, statistics=["nmi"])
    cached = ev.control_scores(size=len(structured_set), n=5)
    floor = ev.size_matched_floor(sizes=(5, len(structured_set)), n_random=5, n_subsets=4)
    assert set(floor["kind"]) == {"control", "query"}
    assert all(a is b for a, b in zip(cached, ev.control_scores(len(structured_set), 5), strict=True))


def test_geneset_evaluation_drops_unresolvable_sets(tiny_graph):
    ev = ms.genesets.GeneSetEvaluation(tiny_graph, {"nope": ["ZZZ_absent"]}, score_method="mean")
    assert ev.resolved == {}
    assert ev.largest == 0


def test_covariate_association_tables_share_columns(scored, tiny_graph, structured_set):
    """The shortcut and the class method return the same table, so plots and pivots work on both."""
    free = ms.genesets.covariate_association(scored, covariate_key="batch", statistics=["nmi"])
    ev = ms.genesets.GeneSetEvaluation(tiny_graph, {"structured": structured_set}, score_method="mean")
    method = ev.covariate_association(covariate_key="group", n_random=2, statistics=["nmi"])
    assert list(free.columns) == list(method.columns)
    assert (free["kind"] == "query").all()


def test_geneset_evaluation_matched_floor(tiny_graph, structured_set):
    ev = ms.genesets.GeneSetEvaluation(tiny_graph, {"structured": structured_set}, score_method="mean", seed=0)
    floor = ev.size_matched_floor(sizes=(5,), n_random=4, n_subsets=3, match=True)
    controls = floor.query("kind == 'control'")
    assert set(controls["gene_set"]) == {"random:structured"}
    assert (controls["n_genes_used"] == 5).all()
    gap = ms.genesets.floor_gap(floor, match=True)
    assert (gap["n_control"] == 4).all()


def test_geneset_evaluation_draws_do_not_depend_on_request_order(tiny_graph, structured_set):
    """Each cache has its own random stream, so drawing subsets first must not change the controls."""
    sets = {"structured": structured_set}
    first = ms.genesets.GeneSetEvaluation(tiny_graph, sets, score_method="mean", seed=3)
    first.subsets("structured", 5, 3)
    second = ms.genesets.GeneSetEvaluation(tiny_graph, sets, score_method="mean", seed=3)
    assert first.control_genes(5, 4) == second.control_genes(5, 4)


def test_size_matched_floor_without_gene_sets_keeps_all_sizes(tiny_graph):
    df = ms.genesets.size_matched_floor(tiny_graph, sizes=(2, 40), n_random=2, score_method="mean")
    assert sorted(df["n_genes"].unique()) == [2, 40]


def test_covariate_association_records_the_covariate(tiny_graph, structured_set):
    ev = ms.genesets.GeneSetEvaluation(tiny_graph, {"structured": structured_set}, score_method="mean", seed=0)
    out = ev.covariate_association(covariate_key="group", n_random=2, statistics=["nmi", "auc"])
    assert set(out["covariate"]) == {"group"}
    ax = ms.pl.covariate_association(out, statistic="auc")
    assert ax.get_xlabel() == "macro one-vs-rest AUC for group"
    assert ax.lines[-1].get_xdata()[0] == ms.metrics.ASSOCIATION_STATISTICS["auc"]  # reference line at the null


def _add_random_graph(adata, key="random", seed=0):
    """A graph on an embedding unrelated to expression: no score is structured on it."""
    import scanpy as sc

    adata.obsm["X_random"] = np.random.default_rng(seed).normal(size=(adata.n_obs, 5))
    sc.pp.neighbors(adata, n_neighbors=10, use_rep="X_random", key_added=key)
    return f"{key}_connectivities"


def test_compare_graphs_reads_each_graph_against_its_own_floor(tiny_graph, structured_set):
    random_key = _add_random_graph(tiny_graph)
    ev = ms.genesets.GeneSetEvaluation(tiny_graph, {"structured": structured_set}, score_method="mean")
    out = ev.compare_graphs(["connectivities", random_key], n_random=10).set_index("graph")
    assert list(out.columns[:3]) == ["gene_set", "n_genes", "value"]
    assert (out["n_control"] == 10).all()
    # The fixture's depth factor is smooth on the expression graph, so random sets reach a high floor there
    # and the structured set sits on it; on the unrelated graph both are near zero.
    assert out.loc["connectivities", "control_mean"] > 0.5
    assert out.loc[random_key, "control_mean"] < 0.1
    assert out.loc["connectivities", "value"] - out.loc["connectivities", "control_mean"] < 0.05
    assert out.loc["connectivities", "percentile"] < 1.0


def test_compare_graphs_scores_once_for_all_graphs(tiny_graph, structured_set, monkeypatch):
    random_key = _add_random_graph(tiny_graph)
    ev = ms.genesets.GeneSetEvaluation(tiny_graph, {"structured": structured_set}, score_method="mean")
    calls = []
    original = ev.score
    monkeypatch.setattr(ev, "score", lambda genes: calls.append(1) or original(genes))
    ev.compare_graphs(["connectivities", random_key], n_random=5)
    assert len(calls) == 1 + 5, "one full-set score plus the controls, independent of the number of graphs"
    ev.size_matched_floor(sizes=[len(structured_set)], n_random=5, n_subsets=1)
    assert len(calls) == 1 + 5 + 1, "the floor reuses the controls and only adds the one subset"


def test_compare_graphs_validates_input(tiny_graph, structured_set):
    with pytest.raises(ValueError, match="graph_keys"):
        ms.genesets.GeneSetEvaluation(tiny_graph, {"s": structured_set}, score_method="mean").compare_graphs([])
    with pytest.raises(ValueError, match="resolved gene set"):
        ms.genesets.GeneSetEvaluation(tiny_graph, score_method="mean").compare_graphs(["connectivities"])
