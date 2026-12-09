import numpy as np
import pandas as pd
import pytest

import metricscape as ms


def test_read_scores_cleans():
    df = pd.DataFrame(
        {
            "dataset_id": ["openproblems/a", "b", "c"],
            "method_id": ["x", "x", "y"],
            "metric_id": ["ari", "kbet", "ari"],
            "metric_value": [0.5, 0.1, np.nan],
        }
    )
    out = ms.io.read_scores(df, drop_metrics=["kbet"])
    assert out.to_dict("records") == [{"dataset_id": "a", "method_id": "x", "metric_id": "ari", "metric_value": 0.5}]
    assert list(out.index) == [0]
    assert len(df) == 3  # input untouched


def test_read_scores_keeps_extra_columns(long_table):
    out = ms.io.read_scores(long_table.assign(extra=1))
    assert "extra" in out.columns
    assert len(out) == len(long_table)


def test_read_scores_missing_columns():
    with pytest.raises(ValueError, match=r"Missing columns: \['metric_value'\]"):
        ms.io.read_scores(pd.DataFrame(columns=["dataset_id", "method_id", "metric_id"]))


def test_read_scores_yaml(tmp_path):
    p = tmp_path / "s.yaml"
    p.write_text("- {dataset_id: a/b, method_id: X, metric_ids: [ari, kbet], metric_values: [1.0, null]}\n")
    df = ms.io.read_scores_yaml(p, drop_metrics=["kbet"])
    assert df.to_dict("records") == [{"dataset_id": "b", "method_id": "x", "metric_id": "ari", "metric_value": 1.0}]


def test_read_scores_yaml_keep_methods(tmp_path):
    p = tmp_path / "s.yaml"
    p.write_text(
        "- {dataset_id: d, method_id: ' ScVI ', metric_ids: [ari, nmi], metric_values: [0.5, 0.6]}\n"
        "- {dataset_id: d, method_id: pca, metric_ids: [ari], metric_values: [0.3]}\n"
        "- {dataset_id: d, method_id: harmony}\n"
    )
    df = ms.io.read_scores_yaml(str(p), keep_methods=["SCVI", "harmony"])
    assert df["method_id"].tolist() == ["scvi", "scvi"]
    assert df["metric_id"].tolist() == ["ari", "nmi"]


def test_read_scores_yaml_empty(tmp_path):
    p = tmp_path / "s.yaml"
    p.write_text("")
    df = ms.io.read_scores_yaml(p)
    assert df.empty
    assert list(df.columns) == list(ms.io.SCORE_COLUMNS)


def test_read_runs(tmp_path):
    for run, metrics in [("r1", "[ari, ilisi]"), ("r2", "[ari]")]:
        (tmp_path / run).mkdir()
        (tmp_path / run / "score_uns.yaml").write_text(
            f"- {{dataset_id: x/d1, method_id: m, metric_ids: {metrics}, metric_values: [1.0, 0.5]}}\n"
        )
    df = ms.io.read_runs([tmp_path / "r1", tmp_path / "r2" / "score_uns.yaml"])
    assert df["run_id"].tolist() == ["r1", "r1", "r2"]
    cov = ms.tl.coverage(df, columns="run_id")
    assert cov.loc["ilisi", "r2"] == 0 and cov.loc["ari", "r2"] == 1


def _citeseq(n=20, genes=5, proteins=3):
    import anndata as ad

    rng = np.random.default_rng(0)
    obs = pd.DataFrame(
        {"lane": rng.choice(["L1", "L2"], n), "ct": rng.choice(["T", "B"], n)}, index=[f"c{i}" for i in range(n)]
    )
    rna = ad.AnnData(rng.poisson(2, (n, genes)).astype(np.float32), obs=obs)
    prot = pd.DataFrame(
        rng.poisson(20, (n, proteins)).astype(np.float32), index=obs.index, columns=["CD3", "CD4", "CD19"]
    )
    return rna, prot


def test_read_citeseq_h5ad(tmp_path):
    rna, prot = _citeseq()
    rna.obsm["protein_counts"] = prot
    rna.write_h5ad(tmp_path / "x.h5ad")
    a = ms.io.read_citeseq(tmp_path / "x.h5ad", batch_key="lane", label_key="ct")
    assert set(a.obs["batch"]) == {"L1", "L2"} and set(a.obs["cell_type"]) == {"T", "B"}
    assert a.obsm["protein_counts"].shape == (20, 3)
    np.testing.assert_array_equal(a.layers["counts"], rna.X)


def test_read_citeseq_h5mu(tmp_path):
    md = pytest.importorskip("mudata")
    import anndata as ad

    rna, prot = _citeseq()
    md.MuData(
        {"rna": rna, "prot": ad.AnnData(prot.to_numpy(), obs=rna.obs[[]], var=pd.DataFrame(index=prot.columns))}
    ).write(tmp_path / "x.h5mu")
    a = ms.io.read_citeseq(tmp_path / "x.h5mu", batch_key="lane", label_key="ct")
    assert list(a.obsm["protein_counts"].columns) == ["CD3", "CD4", "CD19"]
    np.testing.assert_allclose(a.obsm["protein_counts"].to_numpy(), prot.to_numpy())
