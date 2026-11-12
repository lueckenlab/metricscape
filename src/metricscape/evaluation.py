"""Evaluation of the gene sets a label-free metric is scored on.

Two analyses, deliberately kept apart because they answer different questions and have different inputs:

**Batch association of the gene-set score** (:func:`batch_information`) asks whether a gene set carries
batch-associated information *in the expression data*. It takes scores, batch labels and a partition, and
never touches a neighbour graph or an embedding — so it is a property of the gene set and the atlas,
constant across integration models by construction, and belongs in its own table rather than alongside
per-model columns where a constant column reads as a result.

**The size-matched floor** (:func:`size_matched_floor`) asks what Moran's I a gene set of a given size
scores for no biological reason. Because averaging more genes suppresses gene-level noise and converges on
the generic expression axis, the floor rises steeply with set size and saturates; an absolute Moran's I is
uninterpretable without it. The quantity to read is the gap between a real set and its matched controls at
the *same* size, as a percentile of the control distribution (:func:`floor_gap`).

Neither analysis can separate technical batch effects from genuine between-study biology: donors, disease
states and collection sites are confounded with batch by study design. The quantity is batch-*associated*
information, not artefact.
"""

from __future__ import annotations

import warnings
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import pandas as pd

from .genesets import SCORE_PREFIX, gene_subsets, match_genes, matched_random_sets
from .metrics import GRAPH_KEY, get_metric

if TYPE_CHECKING:
    from anndata import AnnData

#: Statistics available to :func:`batch_information`.
BATCH_STATISTICS = ("nmi", "auc", "r2")


def _rng(seed: int | np.random.Generator | None) -> np.random.Generator:
    return seed if isinstance(seed, np.random.Generator) else np.random.default_rng(seed)


def _entropy(labels: np.ndarray) -> float:
    counts = np.unique(labels, return_counts=True)[1]
    p = counts / counts.sum()
    return float(-(p * np.log(p)).sum())


def _mutual_information(score: np.ndarray, batch: np.ndarray, n_bins: int) -> float:
    """Mutual information between a quantile-binned score and batch labels, in nats."""
    bins = min(n_bins, np.unique(score).size)
    if bins < 2:
        return 0.0
    edges = np.quantile(score, np.linspace(0, 1, bins + 1))
    binned = np.digitize(score, edges[1:-1])
    table = pd.crosstab(binned, batch).to_numpy(dtype=float)
    joint = table / table.sum()
    px = joint.sum(axis=1, keepdims=True)
    py = joint.sum(axis=0, keepdims=True)
    nz = joint > 0
    return float((joint[nz] * np.log(joint[nz] / (px @ py)[nz])).sum())


def _nmi(score: np.ndarray, batch: np.ndarray, n_bins: int, n_permutations: int, rng: np.random.Generator) -> float:
    """Permutation-corrected mutual information, normalised by the entropy of the batch labels.

    Finite-sample mutual information is positive by construction, so the mean of a permuted-label null is
    subtracted before normalising; the result is clipped at zero and is comparable to zero by design.
    """
    h_batch = _entropy(batch)
    if h_batch <= 0:
        return 0.0
    observed = _mutual_information(score, batch, n_bins)
    null = np.mean([_mutual_information(score, rng.permutation(batch), n_bins) for _ in range(n_permutations)])
    return float(max(0.0, observed - null) / h_batch)


def _auc(score: np.ndarray, batch: np.ndarray) -> float:
    """Macro one-vs-rest Mann-Whitney AUC, folded so that 0.5 is the null regardless of direction."""
    from scipy.stats import rankdata

    ranks = rankdata(score)
    aucs = []
    for level in np.unique(batch):
        inside = batch == level
        n_in, n_out = int(inside.sum()), int((~inside).sum())
        if n_in == 0 or n_out == 0:
            continue
        auc = (ranks[inside].sum() - n_in * (n_in + 1) / 2) / (n_in * n_out)
        aucs.append(max(auc, 1 - auc))
    return float(np.mean(aucs)) if aucs else float("nan")


def _r2(score: np.ndarray, batch: np.ndarray) -> float:
    """Fraction of score variance between batch means (one-way ANOVA), i.e. location differences only."""
    total = float(((score - score.mean()) ** 2).sum())
    if total == 0:
        return 0.0
    between = sum(
        (batch == level).sum() * (score[batch == level].mean() - score.mean()) ** 2 for level in np.unique(batch)
    )
    return float(between / total)


def _group_masks(adata: AnnData, batch: np.ndarray, partition_key: str | None, min_cells: int) -> list[np.ndarray]:
    """Boolean masks of the partition levels usable for a batch statistic."""
    if partition_key is None:
        groups = [np.ones(adata.n_obs, dtype=bool)]
    else:
        part = adata.obs[partition_key].astype(str).values
        groups = [part == level for level in pd.unique(part)]
    return [g for g in groups if g.sum() >= min_cells and np.unique(batch[g]).size > 1]


def _pooled_statistics(
    score: np.ndarray,
    batch: np.ndarray,
    groups: Sequence[np.ndarray],
    statistics: Sequence[str],
    n_bins: int,
    n_permutations: int,
    rng: np.random.Generator,
    min_cells: int,
) -> tuple[dict[str, float], float, int]:
    """Statistics computed per partition level and pooled by cell count, ignoring non-finite scores."""
    funcs = {
        "nmi": lambda sc, bt: _nmi(sc, bt, n_bins, n_permutations, rng),
        "auc": _auc,
        "r2": _r2,
    }
    finite = np.isfinite(score)
    usable = [g & finite for g in groups]
    usable = [g for g in usable if g.sum() >= min_cells and np.unique(batch[g]).size > 1]
    weights = np.array([g.sum() for g in usable], dtype=float)
    out: dict[str, float] = {}
    for stat in statistics:
        if not usable:
            out[stat] = float("nan")
        else:
            values = np.array([funcs[stat](score[g], batch[g]) for g in usable], dtype=float)
            out[stat] = float(np.average(values, weights=weights))
    return out, float(weights.sum()), len(usable)


def _resolve_scores(
    adata: AnnData,
    score_keys: Sequence[str] | None,
    gene_sets: Mapping[str, Sequence[str]] | None,
    prefix: str,
) -> dict[str, np.ndarray]:
    """Collect score vectors from ``obs``, either by explicit key or by gene-set name."""
    if score_keys is None and gene_sets is None:
        score_keys = [k for k in adata.obs.columns if str(k).startswith(prefix)]
    elif score_keys is None:
        score_keys = [f"{prefix}{name}" for name in gene_sets]

    missing = [k for k in score_keys if k not in adata.obs.columns]
    if missing:
        raise KeyError(f"Score columns not found in adata.obs: {missing}. Run metricscape.genesets.score_gene_sets.")
    return {str(k).removeprefix(prefix): np.asarray(adata.obs[k].values, dtype=float) for k in score_keys}


class GeneSetEvaluation:
    """Shared state for the gene-set analyses, so the random baseline is drawn and scored only once.

    Both analyses need random gene sets: analysis A asks whether a signature carries more batch-associated
    information than arbitrary genes of the same size, and analysis D asks what the metric scores for a set
    of that size for no biological reason. Scoring a draw is the expensive step, so draws and their per-cell
    scores are cached per size and extended on demand — asking for 20 draws and later for 30 scores ten more,
    not thirty.

    Parameters
    ----------
    adata
        Annotated data matrix with log-normalised expression and, for analysis D, a neighbour graph.
    gene_sets
        Mapping of set name to gene names. Names are resolved with :func:`~metricscape.genesets.match_genes`
        and sets that resolve to no genes are dropped.
    layer
        Layer to score. ``None`` uses ``adata.X``.
    graph_key
        ``obsp`` key of the neighbour graph.
    score_method
        ``"score_genes"`` matches the workflow; ``"mean"`` is much cheaper for large sweeps.
    ctrl_size, score_kwargs
        Passed to :func:`scanpy.tl.score_genes`.
    n_bins
        Expression bins for the control sampler.
    fuzzy
        Passed to :func:`~metricscape.genesets.match_genes`.
    seed
        Base random seed. Each size gets its own generator, so extending a size's draws is reproducible.

    Attributes
    ----------
    resolved
        Gene sets after name resolution, excluding empty ones.

    Examples
    --------
    >>> import anndata as ad, numpy as np, pandas as pd
    >>> import metricscape as ms
    >>> rng = np.random.default_rng(0)
    >>> adata = ad.AnnData(np.abs(rng.normal(2, 1, (80, 40))))
    >>> adata.var_names = [f"g{i}" for i in range(40)]
    >>> ev = ms.evaluation.GeneSetEvaluation(adata, {"set": ["g0", "g1", "g2"]}, score_method="mean")
    >>> list(ev.resolved)
    ['set']
    >>> len(ev.control_scores(size=3, n=5))
    5
    >>> len(ev.control_scores(size=3, n=8))  # three more drawn, five reused
    8
    """

    def __init__(
        self,
        adata: AnnData,
        gene_sets: Mapping[str, Sequence[str]],
        layer: str | None = None,
        graph_key: str = GRAPH_KEY,
        score_method: Literal["score_genes", "mean"] = "score_genes",
        ctrl_size: int = 50,
        score_kwargs: Mapping[str, Any] | None = None,
        n_bins: int = 25,
        fuzzy: bool = True,
        seed: int = 0,
    ) -> None:
        self.adata = adata
        self.layer = layer
        self.graph_key = graph_key
        self.score_method = score_method
        self.ctrl_size = ctrl_size
        self.score_kwargs = dict(score_kwargs or {})
        self.n_bins = n_bins
        self.seed = seed
        resolved = {name: match_genes(adata, list(genes), fuzzy=fuzzy) for name, genes in gene_sets.items()}
        self.resolved: dict[str, list[str]] = {name: genes for name, genes in resolved.items() if genes}
        self._profile: pd.DataFrame | None = None
        self._rngs: dict[int, np.random.Generator] = {}
        self._control_genes: dict[int, list[list[str]]] = {}
        self._control_scores: dict[int, list[np.ndarray]] = {}
        self._subsets: dict[tuple[str, int], list[list[str]]] = {}
        self._subset_scores: dict[tuple[str, int], list[np.ndarray]] = {}

    @property
    def profile(self) -> pd.DataFrame:
        """Expression and detection profile of every gene, computed once."""
        if self._profile is None:
            from .genesets import expression_profile

            self._profile = expression_profile(self.adata, layer=self.layer, n_bins=self.n_bins)
        return self._profile

    @property
    def excluded(self) -> set[str]:
        """Genes never drawn as controls: the union of all resolved gene sets."""
        return {g for genes in self.resolved.values() for g in genes}

    @property
    def largest(self) -> int:
        """Length of the largest resolved gene set."""
        return max((len(g) for g in self.resolved.values()), default=0)

    def score(self, genes: Sequence[str]) -> np.ndarray:
        """Score one gene list to a per-cell vector with this object's scoring settings."""
        return _score_values(self.adata, genes, self.score_method, self.ctrl_size, self.layer, self.score_kwargs)

    def _rng(self, size: int) -> np.random.Generator:
        if size not in self._rngs:
            self._rngs[size] = np.random.default_rng([self.seed, size])
        return self._rngs[size]

    def control_genes(self, size: int, n: int) -> list[list[str]]:
        """Random gene sets of ``size`` genes, drawn from outside every gene set, extended on demand."""
        have = self._control_genes.setdefault(size, [])
        if len(have) < n:
            have.extend(
                matched_random_sets(
                    self.adata,
                    size=size,
                    n_sets=n - len(have),
                    exclude=self.excluded,
                    profile=self.profile,
                    seed=self._rng(size),
                )
            )
        return have[:n]

    def control_scores(self, size: int, n: int) -> list[np.ndarray]:
        """Per-cell scores of the control draws, cached so repeated requests do not re-score."""
        genes = self.control_genes(size, n)
        have = self._control_scores.setdefault(size, [])
        for draw in range(len(have), n):
            have.append(self.score(genes[draw]))
        return have[:n]

    def subsets(self, name: str, size: int, n: int) -> list[list[str]]:
        """Distinct subsets of one gene set, extended on demand."""
        key = (name, size)
        have = self._subsets.get(key)
        if have is None or len(have) < n:
            self._subsets[key] = gene_subsets(self.resolved[name], size=size, n_subsets=n, seed=self._rng(size))
            self._subset_scores.pop(key, None)
        return self._subsets[key]

    def subset_scores(self, name: str, size: int, n: int) -> list[np.ndarray]:
        """Per-cell scores of a gene set's subsets, cached."""
        genes = self.subsets(name, size, n)
        have = self._subset_scores.setdefault((name, size), [])
        for draw in range(len(have), len(genes)):
            have.append(self.score(genes[draw]))
        return have

    def batch_information(
        self,
        batch_key: str,
        partition_key: str | None = None,
        statistics: Sequence[Literal["nmi", "auc", "r2"]] = BATCH_STATISTICS,
        n_random: int = 20,
        n_bins: int = 10,
        n_permutations: int = 20,
        min_cells: int = 20,
        seed: int | np.random.Generator | None = 0,
    ) -> pd.DataFrame:
        """Analysis A with a random-gene baseline: batch association per gene set and per control draw.

        Each gene set is scored in full and compared against ``n_random`` random sets **of its own size**,
        so the question is whether the signature carries more batch-associated information than arbitrary
        genes of the same length. The permutation-corrected ``nmi`` already has a null of zero; the random
        baseline answers a different question, namely how much batch a gene set of this size picks up in
        this dataset regardless of what it contains.

        Parameters
        ----------
        batch_key
            ``obs`` column holding the batch labels.
        partition_key
            ``obs`` column to condition on, held **fixed** across models. ``None`` leaves the composition
            confound in place.
        statistics
            Which statistics to compute. Report ``nmi``: ``r2`` and ``auc`` see only location differences.
        n_random
            Control draws per distinct gene-set size. Set to 0 to skip the baseline.
        n_bins
            Quantile bins for the mutual-information estimate; fix it and report it.
        n_permutations
            Permutations of the batch labels for the mutual-information null.
        min_cells
            Partition levels with fewer cells than this are skipped.
        seed
            Random seed or generator for the permutation null.

        Returns
        -------
        Long table with columns ``gene_set``, ``kind`` (``"query"`` or ``"control"``), ``n_genes``,
        ``draw``, ``statistic``, ``value``, ``n_cells`` and ``n_partitions``. Control rows carry
        ``gene_set == "random"`` and one row per draw.
        """
        rng = _rng(seed)
        batch = np.asarray(self.adata.obs[batch_key].astype(str).values)
        groups = _group_masks(self.adata, batch, partition_key, min_cells)

        def _rows(name, kind, genes, draw, score):
            values, n_cells, n_parts = _pooled_statistics(
                score, batch, groups, statistics, n_bins, n_permutations, rng, min_cells
            )
            return [
                {
                    "gene_set": name,
                    "kind": kind,
                    "n_genes": len(genes),
                    "draw": draw,
                    "statistic": stat,
                    "value": values[stat],
                    "n_cells": n_cells,
                    "n_partitions": n_parts,
                }
                for stat in statistics
            ]

        rows: list[dict[str, Any]] = []
        for name, genes in self.resolved.items():
            rows += _rows(name, "query", genes, np.nan, self.score(genes))

        if n_random:
            for size in sorted({len(g) for g in self.resolved.values()}):
                for draw, score in enumerate(self.control_scores(size, n_random)):
                    rows += _rows("random", "control", [None] * size, draw, score)

        return pd.DataFrame(rows)

    def size_matched_floor(
        self,
        sizes: Sequence[int] = (5, 10, 20, 30, 50, 75, 100, 150, 200),
        n_random: int = 25,
        n_subsets: int = 25,
        metric: str = "morans_i",
        **metric_kwargs: Any,
    ) -> pd.DataFrame:
        """Analysis D reusing this object's cached control draws.

        Sizes above the largest gene set are dropped, since a control bigger than every gene set has
        nothing to be compared against, and each gene set is evaluated only up to its own length.

        Parameters
        ----------
        sizes
            Gene-set sizes to evaluate.
        n_random
            Control draws per size. Draws already scored for analysis A are reused.
        n_subsets
            Subsets drawn per gene set per size.
        metric
            Key in :data:`metricscape.metrics.METRICS`.
        **metric_kwargs
            Forwarded to the metric callable.

        Returns
        -------
        Long table with the same columns as :func:`size_matched_floor`.
        """
        metric_fn = get_metric(metric)
        usable = [s for s in sizes if s <= self.largest]
        if not usable:
            raise ValueError(f"no requested size is at most the largest gene set ({self.largest} genes)")

        def _value(score, genes):
            if np.all(np.isnan(score)):
                return float("nan")
            return float(metric_fn(self.adata, score, graph_key=self.graph_key, **metric_kwargs))

        rows: list[dict[str, Any]] = []
        for size in usable:
            for draw, score in enumerate(self.control_scores(size, n_random)):
                rows.append(
                    {
                        "gene_set": "random",
                        "kind": "control",
                        "n_genes": size,
                        "draw": draw,
                        "n_genes_used": size,
                        "value": _value(score, None),
                    }
                )
            for name, genes in self.resolved.items():
                if size > len(genes):
                    continue
                subsets = self.subsets(name, size, n_subsets)
                for draw, score in enumerate(self.subset_scores(name, size, n_subsets)):
                    rows.append(
                        {
                            "gene_set": name,
                            "kind": "query",
                            "n_genes": size,
                            "draw": draw,
                            "n_genes_used": len(subsets[draw]),
                            "value": _value(score, subsets[draw]),
                        }
                    )
        return pd.DataFrame(rows)


def batch_information(
    adata: AnnData,
    batch_key: str,
    partition_key: str | None = None,
    score_keys: Sequence[str] | None = None,
    gene_sets: Mapping[str, Sequence[str]] | None = None,
    statistics: Sequence[Literal["nmi", "auc", "r2"]] = BATCH_STATISTICS,
    n_bins: int = 10,
    n_permutations: int = 20,
    min_cells: int = 20,
    prefix: str = SCORE_PREFIX,
    seed: int | np.random.Generator | None = 0,
) -> pd.DataFrame:
    """Quantify how much batch-associated information each gene-set score carries (analysis A).

    Statistics are computed within each level of ``partition_key`` and pooled weighted by the number of
    cells, which removes the composition confound: batches differ in which cell types they contain, so a
    clean marker signature still looks batch-associated when one study sequenced more of a population.

    ``nmi`` is the statistic to report. ``r2`` and ``auc`` see only *location* differences between batches —
    a score with identical means and a four-fold difference in spread between studies is a real artefact
    that both miss, because AUC is a mean-rank statistic and inherits the limitation.

    Parameters
    ----------
    adata
        Annotated data matrix with gene-set scores in ``obs``.
    batch_key
        ``obs`` column holding the batch (study) labels.
    partition_key
        ``obs`` column to condition on, typically a cell-type annotation or a clustering held **fixed**
        across all models. ``None`` pools all cells and leaves the composition confound in place.
    score_keys
        Explicit ``obs`` columns to evaluate. Defaults to every column starting with ``prefix``.
    gene_sets
        Alternative to ``score_keys``: evaluate ``f"{prefix}{name}"`` for each set name.
    statistics
        Which statistics to compute.
    n_bins
        Number of quantile bins for the mutual-information estimate. The estimate depends on this, so fix
        it and report it; use fewer bins for near-zero-inflated scores.
    n_permutations
        Permutations of the batch labels used for the mutual-information null.
    min_cells
        Partition levels with fewer cells than this are skipped.
    prefix
        ``obs`` key prefix for gene-set scores.
    seed
        Random seed or generator for the permutation null.

    Returns
    -------
    Long table with columns ``gene_set``, ``statistic``, ``value``, ``n_cells`` and ``n_partitions``.

    Examples
    --------
    >>> import anndata as ad, numpy as np, pandas as pd
    >>> import metricscape as ms
    >>> rng = np.random.default_rng(0)
    >>> obs = pd.DataFrame(
    ...     {
    ...         "batch": rng.choice(["b1", "b2"], 200),
    ...         "cell_type": rng.choice(["T", "B"], 200),
    ...     }
    ... )
    >>> adata = ad.AnnData(np.zeros((200, 2)), obs=obs)
    >>> adata.obs["gene_score:clean"] = rng.normal(size=200)
    >>> adata.obs["gene_score:batchy"] = rng.normal(size=200) + (obs["batch"] == "b2").to_numpy() * 3.0
    >>> out = ms.evaluation.batch_information(adata, batch_key="batch", partition_key="cell_type")
    >>> nmi = out.query("statistic == 'nmi'").set_index("gene_set")["value"]
    >>> bool(nmi["batchy"] > 0.3), bool(nmi["clean"] < 0.05)
    (True, True)
    """
    rng = _rng(seed)
    scores = _resolve_scores(adata, score_keys, gene_sets, prefix)
    batch = np.asarray(adata.obs[batch_key].astype(str).values)
    groups = _group_masks(adata, batch, partition_key, min_cells)

    rows = []
    for name, score in scores.items():
        values, n_cells, n_parts = _pooled_statistics(
            score, batch, groups, statistics, n_bins, n_permutations, rng, min_cells
        )
        for stat in statistics:
            rows.append(
                {
                    "gene_set": name,
                    "statistic": stat,
                    "value": values[stat],
                    "n_cells": n_cells,
                    "n_partitions": n_parts,
                }
            )
    return pd.DataFrame(rows)


#: Temporary ``obs`` column used while scoring a draw; removed again by :func:`_score_values`.
_TMP_SCORE = "_metricscape_tmp_score"


def _score_values(
    adata: AnnData,
    genes: Sequence[str],
    method: Literal["score_genes", "mean"],
    ctrl_size: int,
    layer: str | None,
    score_kwargs: Mapping[str, Any] | None = None,
) -> np.ndarray:
    """Score one gene list to a per-cell vector.

    ``score_genes`` needs the full variable set to pick its reference bins, so it is run on ``adata``
    itself via a temporary ``obs`` column that is removed again — copying the object once per draw would
    dominate the runtime of a size sweep.
    """
    from scipy import sparse

    if not len(genes):
        return np.full(adata.n_obs, np.nan)

    if method == "score_genes":
        import scanpy as sc

        try:
            sc.tl.score_genes(
                adata,
                gene_list=list(genes),
                ctrl_size=ctrl_size,
                score_name=_TMP_SCORE,
                use_raw=False,
                layer=layer,
                **(score_kwargs or {}),
            )
            return np.asarray(adata.obs[_TMP_SCORE].values, dtype=float)
        except (RuntimeError, ValueError) as err:
            # One unscoreable draw (too few control genes for `ctrl_size`, for instance) should not abort
            # a whole size sweep; the draw is recorded as nan and shows up in the coverage columns.
            warnings.warn(f"score_genes failed for a draw of {len(genes)} genes: {err}", RuntimeWarning, stacklevel=2)
            return np.full(adata.n_obs, np.nan)
        finally:
            adata.obs.drop(columns=_TMP_SCORE, inplace=True, errors="ignore")

    matrix = adata[:, list(genes)].X if layer is None else adata[:, list(genes)].layers[layer]
    if hasattr(matrix, "compute"):
        matrix = matrix.compute()
    if sparse.issparse(matrix):
        return np.asarray(matrix.mean(axis=1)).ravel()
    return np.asarray(matrix).mean(axis=1)


def size_matched_floor(
    adata: AnnData,
    sizes: Sequence[int] = (5, 10, 20, 30, 50, 75, 100, 150, 200),
    gene_sets: Mapping[str, Sequence[str]] | None = None,
    n_random: int = 25,
    n_subsets: int = 25,
    metric: str = "morans_i",
    match: bool = False,
    score_method: Literal["score_genes", "mean"] = "score_genes",
    ctrl_size: int = 50,
    score_kwargs: Mapping[str, Any] | None = None,
    layer: str | None = None,
    graph_key: str = GRAPH_KEY,
    n_bins: int = 25,
    seed: int | np.random.Generator | None = 0,
    **metric_kwargs: Any,
) -> pd.DataFrame:
    """Metric value against gene-set size, for random controls and for subsets of real sets (analysis D).

    For every size in ``sizes`` this draws ``n_random`` control sets and scores them, giving the floor the
    metric reaches for no biological reason at that size. When ``gene_sets`` are supplied, ``n_subsets``
    nested subsets of each real set are scored at the same sizes, putting real and control sets on one axis
    so the gap at matched size can be read off (:func:`floor_gap`).

    By default one pooled control group is drawn per size and serves as the negative baseline for every
    gene set, which is what makes the floor a single interpretable curve. ``match=True`` instead draws a
    separate control group per gene set, reproducing each set's mean-expression and detection profile;
    that is the stricter comparison, but it yields one null per gene set rather than one baseline, and the
    groups can sit far apart because expression level strongly affects the metric.

    Parameters
    ----------
    adata
        Annotated data matrix with log-normalised expression and a neighbour graph in ``obsp[graph_key]``.
    sizes
        Gene-set sizes to evaluate. When ``gene_sets`` are given, sizes above the largest set are dropped:
        a control bigger than every gene set has nothing to be compared against. Each query set is itself
        only evaluated up to its own length.
    gene_sets
        Real gene sets to place on the size axis. ``None`` computes the control curve only.
    n_random
        Control sets drawn per size (per gene set when ``match=True``).
    n_subsets
        Subsets drawn per real set per size.
    metric
        Key in :data:`metricscape.metrics.METRICS`.
    match
        ``False`` (default) draws one pooled control group per size, labelled ``"random"``. ``True`` draws
        a separate expression-matched group per gene set, labelled ``f"random:{name}"``.
    score_method
        ``"score_genes"`` uses :func:`scanpy.tl.score_genes`, matching the workflow. ``"mean"`` takes the
        mean of the set's expression and is much cheaper for large sweeps.
    ctrl_size
        Reference genes per bin for :func:`scanpy.tl.score_genes`.
    score_kwargs
        Extra keyword arguments for :func:`scanpy.tl.score_genes`, e.g. ``{"n_bins": 5}`` for small panels
        or ``{"ctrl_as_ref": False}``. A draw that cannot be scored is recorded as ``nan`` with a warning
        rather than aborting the sweep.
    layer
        Layer to score. ``None`` uses ``adata.X``.
    graph_key
        ``obsp`` key of the neighbour graph.
    n_bins
        Expression bins for the matched sampler.
    seed
        Random seed or generator.
    **metric_kwargs
        Forwarded to the metric callable.

    Returns
    -------
    Long table with columns ``gene_set`` (``"random"`` for the pooled baseline, ``f"random:{name}"`` when
    ``match=True``), ``kind`` (``"control"`` or ``"query"``), ``n_genes``, ``draw``, ``n_genes_used`` and
    ``value``.
    """
    from .genesets import expression_profile

    rng = _rng(seed)
    metric_fn = get_metric(metric)
    profile = expression_profile(adata, layer=layer, n_bins=n_bins)
    resolved = {name: match_genes(adata, list(genes)) for name, genes in (gene_sets or {}).items()}
    exclude = {g for genes in resolved.values() for g in genes}

    # Controls exist to be compared against the gene sets at a matched size, so a control drawn larger
    # than the biggest gene set has nothing to be compared with. Sizes are capped rather than silently
    # producing control-only rows that no gap can be computed from.
    largest = max((len(g) for g in resolved.values()), default=None)
    if largest is not None:
        sizes = [s for s in sizes if s <= largest]
        if not sizes:
            raise ValueError(f"no requested size is at most the largest gene set ({largest} genes)")

    def _evaluate(genes: Sequence[str]) -> tuple[int, float]:
        values = _score_values(adata, genes, score_method, ctrl_size, layer, score_kwargs)
        if np.all(np.isnan(values)):
            return len(genes), float("nan")
        return len(genes), float(metric_fn(adata, values, graph_key=graph_key, **metric_kwargs))

    rows: list[dict[str, Any]] = []
    templates: list[tuple[str, Sequence[str] | None]] = (
        [(f"random:{name}", genes) for name, genes in resolved.items()] if (match and resolved) else [("random", None)]
    )

    for size in sizes:
        for label, template in templates:
            for draw, genes in enumerate(
                matched_random_sets(
                    adata,
                    size=size,
                    n_sets=n_random,
                    template=template,
                    exclude=exclude,
                    profile=profile,
                    seed=rng,
                )
            ):
                used, value = _evaluate(genes)
                rows.append(
                    {
                        "gene_set": label,
                        "kind": "control",
                        "n_genes": size,
                        "draw": draw,
                        "n_genes_used": used,
                        "value": value,
                    }
                )

        for name, genes in resolved.items():
            if size > len(genes):
                # Nothing to subsample: a row here would repeat the full-set value and draw a flat line
                # past the set's own size. The control curve still extends, which is the point.
                continue
            for draw, subset in enumerate(gene_subsets(genes, size=size, n_subsets=n_subsets, seed=rng)):
                used, value = _evaluate(subset)
                rows.append(
                    {
                        "gene_set": name,
                        "kind": "query",
                        "n_genes": size,
                        "draw": draw,
                        "n_genes_used": used,
                        "value": value,
                    }
                )

    return pd.DataFrame(rows)


def floor_gap(df: pd.DataFrame, match: bool = False) -> pd.DataFrame:
    """Express each gene set's metric value against its size-matched control distribution.

    A raw difference is not comparable across sizes, because both the control mean and its spread change
    with the number of genes. The percentile is the primary readout; the z-score is reported for
    convenience and assumes a roughly symmetric control distribution.

    Parameters
    ----------
    df
        Output of :func:`size_matched_floor`.
    match
        Whether controls were drawn per gene set (``gene_set == f"random:{name}"``) or pooled
        (``gene_set == "random"``, the default).

    Returns
    -------
    One row per gene set and size, with ``value`` (mean over query draws), ``control_mean``,
    ``control_sd``, ``n_control``, ``n_query``, ``percentile`` (fraction of control draws below the query
    mean) and ``z``.
    """
    controls = df[df["kind"] == "control"]
    rows = []
    for (name, size), grp in df[df["kind"] == "query"].groupby(["gene_set", "n_genes"], observed=True):
        key = f"random:{name}" if match else "random"
        ref = controls[(controls["gene_set"] == key) & (controls["n_genes"] == size)]["value"].to_numpy()
        ref = ref[~np.isnan(ref)]
        value = float(grp["value"].mean())
        sd = float(ref.std(ddof=1)) if ref.size > 1 else float("nan")
        # Controls can be numerically identical (few genes, strong shared component), leaving a spread of
        # ~1e-16 that would turn into an absurd z. Treat that as no usable spread.
        degenerate = not np.isfinite(sd) or sd <= 1e-12 * max(1.0, abs(float(ref.mean())) if ref.size else 1.0)
        rows.append(
            {
                "gene_set": name,
                "n_genes": size,
                "value": value,
                "control_mean": float(ref.mean()) if ref.size else float("nan"),
                "control_sd": sd,
                "n_control": int(ref.size),
                "n_query": int(grp["value"].notna().sum()),
                "percentile": float((ref < value).mean()) if ref.size else float("nan"),
                "z": float("nan") if degenerate else float((value - ref.mean()) / sd),
            }
        )
    return pd.DataFrame(rows).sort_values(["gene_set", "n_genes"]).reset_index(drop=True)
