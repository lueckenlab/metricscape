import matplotlib

matplotlib.use("Agg")

import os
from pathlib import Path

import anndata as ad
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

import metricscape as ms


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


@pytest.fixture
def scores() -> pd.DataFrame:
    """Simulated benchmark: one real method with an imbalance-sensitive ``ilisi``, plus a positive and negative control."""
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


REPRO_GENE_SETS = Path(
    os.environ.get(
        "SCATLASTB_REPRODUCIBILITY_GENE_SETS",
        Path.home() / "workspace" / "scAtlasTb_reproducibility" / "configs" / "gene_sets.yaml",
    )
)


@pytest.fixture
def repro_gene_sets() -> Path:
    """Path to the scAtlasTb_reproducibility marker-gene config, skipped when the repo is not checked out."""
    if not REPRO_GENE_SETS.exists():
        pytest.skip(f"{REPRO_GENE_SETS} not available")
    return REPRO_GENE_SETS


def _counts(rng, n_obs, n_vars, rate=3.0) -> np.ndarray:
    return np.log1p(rng.poisson(rate, size=(n_obs, n_vars)).astype(float))


@pytest.fixture
def tiny() -> ad.AnnData:
    """40 cells x 80 genes of log-normalised noise, named ``gene0`` ... ``gene79``."""
    rng = np.random.default_rng(0)
    adata = ad.AnnData(_counts(rng, 40, 80))
    adata.var_names = [f"gene{i}" for i in range(adata.n_vars)]
    adata.obs_names = [f"cell{i}" for i in range(adata.n_obs)]
    return adata


@pytest.fixture
def tiny_graded() -> ad.AnnData:
    """60 cells x 80 genes whose mean expression increases with gene index."""
    rng = np.random.default_rng(1)
    base = _counts(rng, 60, 80, rate=1.0)
    base += np.linspace(0, 4, 80)[None, :]
    adata = ad.AnnData(base)
    adata.var_names = [f"gene{i}" for i in range(adata.n_vars)]
    return adata


@pytest.fixture
def structured_set() -> list[str]:
    """The genes that :func:`tiny_graph` elevates in one cell group."""
    return [f"gene{i}" for i in range(10)]


@pytest.fixture
def tiny_graph() -> ad.AnnData:
    """150 cells x 60 genes with three groups, a shared depth factor, and a neighbour graph.

    The depth factor tracks the groups and is added to every gene, which is what makes the Moran's I
    floor rise as more genes are averaged into a score. ``gene0``-``gene9`` carry an extra group-0
    signal on top.
    """
    import scanpy as sc

    rng = np.random.default_rng(2)
    n_obs, n_vars = 150, 60
    group = rng.choice([0, 1, 2], n_obs, p=[0.4, 0.35, 0.25])
    depth = np.array([0.0, 1.0, 2.0])[group] + rng.normal(0, 0.2, n_obs)
    X = _counts(rng, n_obs, n_vars, rate=1.0) + depth[:, None]
    X[group == 0, :10] += 4.0

    adata = ad.AnnData(X)
    adata.var_names = [f"gene{i}" for i in range(n_vars)]
    adata.obs["group"] = pd.Categorical(group)
    adata.obs["structured"] = X[:, :10].mean(axis=1)
    adata.obs["noise"] = rng.normal(size=n_obs)
    sc.pp.pca(adata, n_comps=10)
    sc.pp.neighbors(adata, n_neighbors=10)
    return adata


@pytest.fixture
def scored() -> ad.AnnData:
    """600 cells with three gene-set scores: clean, batch-shifted, and batch-dispersed (equal means)."""
    rng = np.random.default_rng(3)
    n = 600
    obs = pd.DataFrame(
        {
            "batch": rng.choice(["b1", "b2"], n),
            "cell_type": rng.choice(["T", "B"], n),
        }
    )
    adata = ad.AnnData(np.zeros((n, 2), dtype=float), obs=obs)
    adata.obs["gene_score:clean"] = rng.normal(size=n)
    adata.obs["gene_score:batchy"] = rng.normal(size=n) + (obs["batch"] == "b2").to_numpy() * 3.0
    scale = np.where(obs["batch"].to_numpy() == "b2", 2.0, 0.3)
    adata.obs["gene_score:dispersion"] = rng.normal(size=n) * scale
    return adata


@pytest.fixture
def composition() -> ad.AnnData:
    """400 cells where batches differ in cell-type composition but no score has a batch effect."""
    rng = np.random.default_rng(4)
    n = 400
    cell_type = rng.choice(["T", "B"], n, p=[0.5, 0.5])
    p_batch = np.where(cell_type == "T", 0.8, 0.2)
    batch = np.where(rng.random(n) < p_batch, "b1", "b2")
    obs = pd.DataFrame({"batch": batch, "cell_type": cell_type})
    adata = ad.AnnData(np.zeros((n, 2), dtype=float), obs=obs)
    adata.obs["gene_score:composition_only"] = (cell_type == "T") * 3.0 + rng.normal(0, 0.5, n)
    return adata


@pytest.fixture
def long_table() -> pd.DataFrame:
    """Small hand-written score table: 2 datasets x 3 methods x 2 metrics."""
    rows = [
        (d, m, metric, v)
        for d in ["d1", "d2"]
        for m, (a, b) in {"m1": (0.9, 0.2), "m2": (0.5, 0.5), "m3": (0.1, 0.8)}.items()
        for metric, v in [("ari", a), ("ilisi", b)]
    ]
    return pd.DataFrame(rows, columns=list(ms.io.SCORE_COLUMNS))
