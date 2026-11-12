import numpy as np
import pytest

import metricscape as ms


def test_read_gene_sets_nested_and_flat(tmp_path):
    nested = tmp_path / "nested.yaml"
    nested.write_text("MARKER_GENES:\n  blood:\n    T: [CD3D, CD3E]\n    B: [MS4A1]\n")
    assert ms.genesets.read_gene_sets(nested) == {"blood/T": ["CD3D", "CD3E"], "blood/B": ["MS4A1"]}
    assert ms.genesets.read_gene_sets(nested, collection="blood") == {"T": ["CD3D", "CD3E"], "B": ["MS4A1"]}

    flat = tmp_path / "flat.yaml"
    flat.write_text("T: [CD3D]\n")
    assert ms.genesets.read_gene_sets(flat, key=None) == {"T": ["CD3D"]}


def test_read_gene_sets_reproducibility_config(repro_gene_sets):
    """The real scAtlasTb_reproducibility config, if the repo is available."""
    sets = ms.genesets.read_gene_sets(repro_gene_sets)
    assert sets, "no gene sets parsed"
    assert all(isinstance(v, list) and v for v in sets.values())
    assert all("/" in k for k in sets), "expected collection/set names from the nested config"


def test_match_genes_fuzzy(tiny):
    exact = ms.genesets.match_genes(tiny, ["gene0", "gene1"], fuzzy=False)
    assert exact == ["gene0", "gene1"]
    # 'gene1' is an exact hit, so fuzzy expansion applies only to the absent pattern
    fuzzy = ms.genesets.match_genes(tiny, ["gene1", "NOT_A_GENE"], fuzzy=True)
    assert fuzzy == ["gene1"]
    assert len(ms.genesets.match_genes(tiny, ["gene1"], fuzzy=True)) == 1


def test_score_gene_sets_writes_workflow_keys(tiny):
    keys = ms.genesets.score_gene_sets(tiny, {"setA": ["gene0", "gene1", "gene2"]}, ctrl_size=5)
    assert keys == ["gene_score:setA"]
    assert "gene_score:setA" in tiny.obs
    assert np.isfinite(tiny.obs["gene_score:setA"]).all()


def test_score_gene_sets_skips_unresolvable(tiny):
    assert ms.genesets.score_gene_sets(tiny, {"nope": ["ZZZ_absent"]}, ctrl_size=5, fuzzy=False) == []


def test_expression_profile_shape(tiny):
    profile = ms.genesets.expression_profile(tiny, n_bins=5)
    assert list(profile.columns) == ["mean", "detection", "bin"]
    assert len(profile) == tiny.n_vars
    assert profile["detection"].between(0, 1).all()


@pytest.mark.parametrize("match", [False, True])
def test_matched_random_sets_size_and_exclusion(tiny, match):
    template = ["gene0", "gene1", "gene2", "gene3"]
    draws = ms.genesets.matched_random_sets(
        tiny, size=4, n_sets=3, template=template if match else None, exclude=template, seed=0
    )
    assert len(draws) == 3
    for genes in draws:
        assert len(genes) == 4
        assert not set(genes) & set(template)
        assert len(set(genes)) == len(genes)


def test_matched_random_sets_tracks_expression_level(tiny_graded):
    """Controls matched to high-expression genes should be higher-expressed than unmatched draws."""
    profile = ms.genesets.expression_profile(tiny_graded, n_bins=10)
    top = profile["mean"].sort_values().index[-10:].tolist()
    matched = ms.genesets.matched_random_sets(tiny_graded, size=10, n_sets=20, template=top, profile=profile, seed=0)
    unmatched = ms.genesets.matched_random_sets(tiny_graded, size=10, n_sets=20, exclude=top, profile=profile, seed=0)
    mean_matched = np.mean([profile.loc[g, "mean"].mean() for g in matched])
    mean_unmatched = np.mean([profile.loc[g, "mean"].mean() for g in unmatched])
    assert mean_matched > mean_unmatched


def test_gene_subsets_sizes():
    genes = [f"g{i}" for i in range(10)]
    assert ms.genesets.gene_subsets(genes, size=10, n_subsets=5) == [genes]
    subsets = ms.genesets.gene_subsets(genes, size=4, n_subsets=5, seed=0)
    assert len(subsets) == 5
    assert all(len(s) == 4 and len(set(s)) == 4 for s in subsets)


def test_gene_subsets_exhaustive_when_cheap():
    genes = ["A", "B", "C", "D"]
    subsets = ms.genesets.gene_subsets(genes, size=2, n_subsets=50)
    assert len(subsets) == 6  # comb(4, 2), not 50
    assert len({frozenset(s) for s in subsets}) == 6


def test_gene_subsets_sampled_are_distinct():
    genes = [f"g{i}" for i in range(30)]
    subsets = ms.genesets.gene_subsets(genes, size=5, n_subsets=40, seed=0)
    assert len(subsets) == 40
    assert len({frozenset(s) for s in subsets}) == 40


def test_score_gene_sets_ignores_raw_by_default(tiny):
    """A raw slot holding counts must not be scored instead of log-normalised X."""
    import anndata as ad
    import numpy as np

    counts = np.expm1(np.asarray(tiny.X)) * 1000  # raw-count-scale values
    tiny.raw = ad.AnnData(counts, var=tiny.var.copy(), obs=tiny.obs.copy())

    ms.genesets.score_gene_sets(tiny, {"s": ["gene0", "gene1", "gene2"]}, ctrl_size=5, n_bins=5)
    from_x = tiny.obs["gene_score:s"].to_numpy().copy()
    ms.genesets.score_gene_sets(tiny, {"s": ["gene0", "gene1", "gene2"]}, ctrl_size=5, n_bins=5, use_raw=True)
    from_raw = tiny.obs["gene_score:s"].to_numpy()

    assert np.abs(from_x).max() < np.abs(from_raw).max() / 10
