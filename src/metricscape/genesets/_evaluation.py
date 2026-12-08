"""Evaluation of the gene sets a label-free metric is scored on.

Two analyses, deliberately kept apart because they answer different questions and have different inputs:

**Covariate association of the gene-set score** (:meth:`GeneSetEvaluation.covariate_association`) asks how
much information a gene-set score carries about a categorical covariate *in the expression data*: a
technical one such as batch or sequencing depth, or a biological one such as cell type. It takes scores,
covariate labels and a partition, and never touches a neighbour graph or an embedding — so it is a property
of the gene set and the atlas, constant across integration models by construction, and belongs in its own
table rather than alongside per-model columns where a constant column reads as a result.

**The size-matched floor** (:meth:`GeneSetEvaluation.size_matched_floor`) asks what Moran's I a gene set of
a given size scores for no biological reason. Because averaging more genes suppresses gene-level noise and
converges on the generic expression axis, the floor rises steeply with set size and saturates; an absolute
Moran's I is uninterpretable without it. The quantity to read is the gap between a real set and its controls
at the *same* size, as a percentile of the control distribution (:func:`floor_gap`).

Both analyses need random gene sets, and scoring them is the expensive step, so :class:`GeneSetEvaluation`
holds the draws and their scores and both analyses read from the same cache. The module-level
:func:`covariate_association` and :func:`size_matched_floor` are one-call shortcuts for when nothing is reused.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any, Literal, cast

import numpy as np
import pandas as pd

from metricscape.metrics import ASSOCIATION_STATISTICS, GRAPH_KEY, get_metric, pooled_association

from ._match import match_genes
from ._sampling import expression_profile, gene_subsets, matched_random_sets
from ._scoring import SCORE_PREFIX, score_values

if TYPE_CHECKING:
    from anndata import AnnData

#: Label of the pooled control group in result tables; per-set groups are ``f"{RANDOM}:{name}"``.
RANDOM = "random"

#: Default gene-set sizes for :meth:`GeneSetEvaluation.size_matched_floor`.
DEFAULT_SIZES = (5, 10, 20, 30, 50, 75, 100, 150, 200)


def _association_rows(
    name: str,
    kind: str,
    n_genes: float,
    draw: float,
    score: np.ndarray,
    covariate: str,
    labels: np.ndarray,
    partition: np.ndarray | None,
    statistics: Sequence[str],
    **kwargs: Any,
) -> list[dict[str, Any]]:
    """Rows of the covariate-association table for one score vector, one per statistic."""
    values, n_cells, n_parts = pooled_association(score, labels, partition, statistics, **kwargs)
    return [
        {
            "gene_set": name,
            "covariate": covariate,
            "kind": kind,
            "n_genes": n_genes,
            "draw": draw,
            "statistic": stat,
            "value": values[stat],
            "n_cells": n_cells,
            "n_partitions": n_parts,
        }
        for stat in statistics
    ]


def _labels(adata: AnnData, key: str | None) -> np.ndarray | None:
    return None if key is None else np.asarray(adata.obs[key].astype(str).values)


def _covariate(adata: AnnData, key: str) -> np.ndarray:
    return np.asarray(adata.obs[key].astype(str).values)


class GeneSetEvaluation:
    """Gene sets on one dataset, with random controls drawn and scored once and shared between analyses.

    Draws and their per-cell scores are cached per size (and per template gene set for matched controls)
    and extended on demand — asking for 20 draws and later for 30 scores ten more, not thirty. Every cache
    has its own random stream derived from ``seed``, so results do not depend on the order of requests.

    Parameters
    ----------
    adata
        Annotated data matrix with log-normalised expression and, for the size-matched floor, a neighbour
        graph.
    gene_sets
        Mapping of set name to gene names. Names are resolved with :func:`~metricscape.genesets.match_genes`
        and sets that resolve to no genes are dropped. ``None`` evaluates controls only.
    layer
        Layer to score. ``None`` uses ``adata.X``.
    graph_key
        ``obsp`` key of the neighbour graph.
    score_method, ctrl_size, score_kwargs
        Passed to :func:`~metricscape.genesets.score_values`. ``"score_genes"`` matches the workflow;
        ``"mean"`` is much cheaper for large sweeps.
    n_bins
        Expression bins for the control sampler.
    fuzzy
        Passed to :func:`~metricscape.genesets.match_genes`.
    seed
        Base random seed. ``None`` draws a fresh one.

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
    >>> ev = ms.genesets.GeneSetEvaluation(adata, {"set": ["g0", "g1", "g2"]}, score_method="mean")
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
        gene_sets: Mapping[str, Sequence[str]] | None = None,
        layer: str | None = None,
        graph_key: str = GRAPH_KEY,
        score_method: Literal["score_genes", "mean"] = "score_genes",
        ctrl_size: int = 50,
        score_kwargs: Mapping[str, Any] | None = None,
        n_bins: int = 25,
        fuzzy: bool = True,
        seed: int | None = 0,
    ) -> None:
        self.adata = adata
        self.layer = layer
        self.graph_key = graph_key
        self.score_method = score_method
        self.ctrl_size = ctrl_size
        self.score_kwargs = dict(score_kwargs or {})
        self.n_bins = n_bins
        self.seed = int(cast(int, np.random.SeedSequence(seed).entropy))
        resolved = {name: match_genes(adata, list(genes), fuzzy=fuzzy) for name, genes in (gene_sets or {}).items()}
        self.resolved: dict[str, list[str]] = {name: genes for name, genes in resolved.items() if genes}
        self._profile: pd.DataFrame | None = None
        self._rngs: dict[tuple[int, ...], np.random.Generator] = {}
        self._control_genes: dict[tuple[str | None, int], list[list[str]]] = {}
        self._control_scores: dict[tuple[str | None, int], list[np.ndarray]] = {}
        self._subsets: dict[tuple[str, int], list[list[str]]] = {}
        self._subset_scores: dict[tuple[str, int], list[np.ndarray]] = {}
        self._set_scores: dict[str, np.ndarray] = {}

    @property
    def profile(self) -> pd.DataFrame:
        """Expression and detection profile of every gene, computed once."""
        if self._profile is None:
            self._profile = expression_profile(self.adata, layer=self.layer, n_bins=self.n_bins)
        return self._profile

    @property
    def excluded(self) -> set[str]:
        """Union of all resolved gene sets, which are never drawn as controls."""
        return {g for genes in self.resolved.values() for g in genes}

    @property
    def largest(self) -> int:
        """Length of the largest resolved gene set."""
        return max((len(g) for g in self.resolved.values()), default=0)

    def score(self, genes: Sequence[str]) -> np.ndarray:
        """Score one gene list to a per-cell vector with this object's scoring settings."""
        return score_values(self.adata, genes, self.score_method, self.ctrl_size, self.layer, self.score_kwargs)

    def set_score(self, name: str) -> np.ndarray:
        """Per-cell score of one resolved gene set in full, cached."""
        if name not in self._set_scores:
            self._set_scores[name] = self.score(self.resolved[name])
        return self._set_scores[name]

    def _rng(self, stream: int, size: int, name: str | None = None) -> np.random.Generator:
        """Independent generator per cache entry, so extending one cache never shifts another."""
        index = 0 if name is None else list(self.resolved).index(name) + 1
        key = (stream, size, index)
        if key not in self._rngs:
            self._rngs[key] = np.random.default_rng([self.seed, *key])
        return self._rngs[key]

    def control_genes(self, size: int, n: int, template: str | None = None) -> list[list[str]]:
        """Random gene sets of ``size`` genes, drawn from outside every gene set, extended on demand.

        Parameters
        ----------
        size
            Genes per draw.
        n
            Number of draws.
        template
            Name of a resolved gene set whose expression and detection profile the draws should match.
            ``None`` draws one pooled control group shared by all gene sets.
        """
        have = self._control_genes.setdefault((template, size), [])
        if len(have) < n:
            have.extend(
                matched_random_sets(
                    self.adata,
                    size=size,
                    n_sets=n - len(have),
                    template=None if template is None else self.resolved[template],
                    exclude=self.excluded,
                    profile=self.profile,
                    seed=self._rng(0, size, template),
                )
            )
        return have[:n]

    def control_scores(self, size: int, n: int, template: str | None = None) -> list[np.ndarray]:
        """Per-cell scores of :meth:`control_genes`, cached so repeated requests do not re-score."""
        genes = self.control_genes(size, n, template)
        have = self._control_scores.setdefault((template, size), [])
        for draw in range(len(have), n):
            have.append(self.score(genes[draw]))
        return have[:n]

    def subsets(self, name: str, size: int, n: int) -> list[list[str]]:
        """Distinct subsets of one gene set, see :func:`~metricscape.genesets.gene_subsets`."""
        key = (name, size)
        have = self._subsets.get(key)
        if have is None or len(have) < n:
            self._subsets[key] = gene_subsets(
                self.resolved[name], size=size, n_subsets=n, seed=self._rng(1, size, name)
            )
            self._subset_scores.pop(key, None)
        return self._subsets[key]

    def subset_scores(self, name: str, size: int, n: int) -> list[np.ndarray]:
        """Per-cell scores of :meth:`subsets`, cached."""
        genes = self.subsets(name, size, n)
        have = self._subset_scores.setdefault((name, size), [])
        for draw in range(len(have), len(genes)):
            have.append(self.score(genes[draw]))
        return have

    def covariate_association(
        self,
        covariate_key: str,
        partition_key: str | None = None,
        statistics: Sequence[str] = tuple(ASSOCIATION_STATISTICS),
        n_random: int = 20,
        n_bins: int = 10,
        n_permutations: int = 20,
        min_cells: int = 20,
        seed: int | np.random.Generator | None = 0,
    ) -> pd.DataFrame:
        """Association of each gene-set score with a covariate, against random gene sets of the same size.

        Each gene set is scored in full and compared against ``n_random`` random sets **of its own size**,
        so the question is whether the signature carries more information about the covariate than
        arbitrary genes of the same length.

        Parameters
        ----------
        covariate_key
            ``obs`` column holding the categorical covariate: batch, donor, a depth grouping, cell type.
        partition_key
            ``obs`` column to condition on, held **fixed** across models. ``None`` leaves the composition
            confound in place. See :func:`~metricscape.metrics.pooled_association`.
        statistics
            Which of :data:`~metricscape.metrics.ASSOCIATION_STATISTICS` to compute.
        n_random
            Control draws per distinct gene-set size. Set to 0 to skip the baseline.
        n_bins
            Quantile bins for the mutual-information estimate; fix it and report it.
        n_permutations
            Permutations of the covariate labels for the mutual-information null.
        min_cells
            Partition levels with fewer cells than this are skipped.
        seed
            Random seed or generator for the permutation null.

        Returns
        -------
        Long table with columns ``gene_set``, ``covariate``, ``kind`` (``"query"`` or ``"control"``),
        ``n_genes``, ``draw``, ``statistic``, ``value``, ``n_cells`` and ``n_partitions``. Control rows carry
        ``gene_set == "random"`` and one row per draw.

        Notes
        -----
        Read each query value against its control rows, not only against the statistic's null: random genes
        also pick up covariates that act on expression globally, such as sequencing depth, and more strongly
        in small sets, so a value above the null can still sit inside the control range. Controls are drawn
        once per distinct gene-set size and shared by all sets of that size. See :doc:`/metrics` for the two
        reference points and for when a high value is desirable.
        """
        labels = _covariate(self.adata, covariate_key)
        partition = _labels(self.adata, partition_key)
        kwargs = {
            "n_bins": n_bins,
            "n_permutations": n_permutations,
            "min_cells": min_cells,
            "seed": np.random.default_rng(seed),
        }

        rows: list[dict[str, Any]] = []
        for name, genes in self.resolved.items():
            rows += _association_rows(
                name,
                "query",
                len(genes),
                np.nan,
                self.set_score(name),
                covariate_key,
                labels,
                partition,
                statistics,
                **kwargs,
            )
        if n_random:
            for size in sorted({len(g) for g in self.resolved.values()}):
                for draw, score in enumerate(self.control_scores(size, n_random)):
                    rows += _association_rows(
                        RANDOM, "control", size, draw, score, covariate_key, labels, partition, statistics, **kwargs
                    )
        return pd.DataFrame(rows)

    def compare_graphs(
        self,
        graph_keys: Sequence[str],
        n_random: int = 25,
        metric: str = "morans_i",
        **metric_kwargs: Any,
    ) -> pd.DataFrame:
        """Each gene set's metric value on several graphs, each read against its own size-matched floor.

        Typical graphs are the unintegrated and the integrated graph of the same cells, or the graphs of all
        integration models in a benchmark. Scores do not depend on the graph, so the gene sets and their
        controls are scored once and only the metric is recomputed per graph.

        Parameters
        ----------
        graph_keys
            ``obsp`` keys of the graphs to compare.
        n_random
            Control draws per gene-set size; the pooled controls of :meth:`size_matched_floor` are reused.
        metric
            Key in :data:`metricscape.metrics.METRICS`.
        **metric_kwargs
            Forwarded to the metric callable.

        Returns
        -------
        One row per graph and gene set, with ``graph``, ``gene_set``, ``n_genes``, ``value`` (the full gene
        set) and the columns of :func:`floor_gap` (``control_mean``, ``control_sd``, ``n_control``,
        ``percentile``, ``z``) computed against controls of the set's own size on the same graph.

        Notes
        -----
        The floor is recomputed per graph because it differs between graphs: a graph that keeps more
        generic expression structure, such as sequencing depth, gives random gene sets a higher value too.
        Compare a gene set across graphs by its position against each floor, not by the raw difference.

        A value that stays above its floor on both the unintegrated and the integrated graph is structure
        that does not depend on batch structure in the graph. A value that falls to its floor once batch
        effects are removed was carried by them. Across many models, removing batch effects and removing
        biology both lower the value, so a trend over models is ambiguous; the unintegrated-versus-integrated
        pair is the comparison where the biology can be argued to be intact.
        """
        if not graph_keys:
            raise ValueError("graph_keys is empty")
        if not self.resolved:
            raise ValueError("compare_graphs needs at least one resolved gene set")
        metric_fn = get_metric(metric)

        def _value(score: np.ndarray, graph_key: str) -> float:
            if np.all(np.isnan(score)):
                return float("nan")
            return float(metric_fn(self.adata, score, graph_key=graph_key, **metric_kwargs))

        sizes = sorted({len(g) for g in self.resolved.values()})
        rows: list[dict[str, Any]] = []
        for graph_key in graph_keys:
            for size in sizes:
                for draw, score in enumerate(self.control_scores(size, n_random)):
                    value = _value(score, graph_key)
                    rows.append(
                        {
                            "graph": graph_key,
                            "gene_set": RANDOM,
                            "kind": "control",
                            "n_genes": size,
                            "draw": draw,
                            "value": value,
                        }
                    )
            for name, genes in self.resolved.items():
                rows.append(
                    {
                        "graph": graph_key,
                        "gene_set": name,
                        "kind": "query",
                        "n_genes": len(genes),
                        "draw": 0,
                        "value": _value(self.set_score(name), graph_key),
                    }
                )
        table = pd.DataFrame(rows)
        gaps = [floor_gap(grp).assign(graph=key) for key, grp in table.groupby("graph", sort=False)]
        out = pd.concat(gaps, ignore_index=True).drop(columns="n_query")
        return out[["graph", *[c for c in out.columns if c != "graph"]]]

    def size_matched_floor(
        self,
        sizes: Sequence[int] = DEFAULT_SIZES,
        n_random: int = 25,
        n_subsets: int = 25,
        metric: str = "morans_i",
        match: bool = False,
        **metric_kwargs: Any,
    ) -> pd.DataFrame:
        """Metric value against gene-set size, for random controls and for subsets of the gene sets.

        For every size this scores ``n_random`` control sets, giving the floor the metric reaches for no
        biological reason at that size, and ``n_subsets`` subsets of each gene set at the same size, putting
        real and control sets on one axis so the gap at matched size can be read off (:func:`floor_gap`).

        By default one pooled control group is drawn per size and serves as the negative baseline for every
        gene set, which is what makes the floor a single interpretable curve. ``match=True`` instead draws a
        separate control group per gene set, reproducing each set's mean-expression and detection profile;
        that is the stricter comparison, but it yields one null per gene set rather than one baseline, and
        the groups can sit far apart because expression level strongly affects the metric.

        Sizes above the largest gene set are dropped, since a control bigger than every gene set has nothing
        to be compared against, and each gene set is evaluated only up to its own length. Without gene sets
        every size is kept and only the control curve is computed.

        Parameters
        ----------
        sizes
            Gene-set sizes to evaluate.
        n_random
            Control draws per size (per gene set when ``match=True``). Draws already scored by
            :meth:`covariate_association` are reused.
        n_subsets
            Subsets drawn per gene set per size.
        metric
            Key in :data:`metricscape.metrics.METRICS`.
        match
            ``False`` draws one pooled control group per size, labelled ``"random"``. ``True`` draws an
            expression-matched group per gene set, labelled ``f"random:{name}"``.
        **metric_kwargs
            Forwarded to the metric callable.

        Returns
        -------
        Long table with columns ``gene_set``, ``kind`` (``"control"`` or ``"query"``), ``n_genes``,
        ``draw``, ``n_genes_used`` and ``value``.
        """
        metric_fn = get_metric(metric)
        if self.resolved:
            sizes = [s for s in sizes if s <= self.largest]
            if not sizes:
                raise ValueError(f"no requested size is at most the largest gene set ({self.largest} genes)")

        def _row(label: str, kind: str, size: int, draw: int, genes: Sequence[str], score: np.ndarray):
            value = (
                float("nan")
                if np.all(np.isnan(score))
                else float(metric_fn(self.adata, score, graph_key=self.graph_key, **metric_kwargs))
            )
            return {
                "gene_set": label,
                "kind": kind,
                "n_genes": size,
                "draw": draw,
                "n_genes_used": len(genes),
                "value": value,
            }

        templates: list[str | None] = list(self.resolved) if (match and self.resolved) else [None]
        rows: list[dict[str, Any]] = []
        for size in sizes:
            for template in templates:
                label = RANDOM if template is None else f"{RANDOM}:{template}"
                genes = self.control_genes(size, n_random, template)
                for draw, score in enumerate(self.control_scores(size, n_random, template)):
                    rows.append(_row(label, "control", size, draw, genes[draw], score))
            for name, members in self.resolved.items():
                if size > len(members):
                    # Nothing to subsample: a row here would repeat the full-set value and draw a flat line
                    # past the set's own size. The control curve still extends, which is the point.
                    continue
                subsets = self.subsets(name, size, n_subsets)
                for draw, score in enumerate(self.subset_scores(name, size, n_subsets)):
                    rows.append(_row(name, "query", size, draw, subsets[draw], score))
        return pd.DataFrame(rows)


def covariate_association(
    adata: AnnData,
    covariate_key: str,
    partition_key: str | None = None,
    score_keys: Sequence[str] | None = None,
    gene_sets: Mapping[str, Sequence[str]] | None = None,
    statistics: Sequence[str] = tuple(ASSOCIATION_STATISTICS),
    n_bins: int = 10,
    n_permutations: int = 20,
    min_cells: int = 20,
    prefix: str = SCORE_PREFIX,
    seed: int | np.random.Generator | None = 0,
) -> pd.DataFrame:
    """Association of gene-set scores already stored in ``adata.obs`` with a covariate, without a baseline.

    Use this for scores computed elsewhere, e.g. by the scAtlasTb workflow or
    :func:`~metricscape.genesets.score_gene_sets`. To compare against random gene sets of the same size, use
    :meth:`GeneSetEvaluation.covariate_association`, which returns the same table with control rows added
    and describes how to read it.

    Parameters
    ----------
    adata
        Annotated data matrix with gene-set scores in ``obs``.
    covariate_key
        ``obs`` column holding the categorical covariate: batch, donor, a depth grouping, cell type.
    partition_key
        ``obs`` column to condition on, typically a cell-type annotation or a clustering held **fixed**
        across all models. ``None`` pools all cells and leaves the composition confound in place.
    score_keys
        Explicit ``obs`` columns to evaluate. Defaults to every column starting with ``prefix``.
    gene_sets
        Alternative to ``score_keys``: evaluate ``f"{prefix}{name}"`` for each set name.
    statistics, n_bins, n_permutations, min_cells
        See :meth:`GeneSetEvaluation.covariate_association`.
    prefix
        ``obs`` key prefix for gene-set scores.
    seed
        Random seed or generator for the permutation null.

    Returns
    -------
    The table of :meth:`GeneSetEvaluation.covariate_association`, with query rows only. ``n_genes`` is the
    length of the gene list when ``gene_sets`` is given and ``nan`` otherwise.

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
    >>> out = ms.genesets.covariate_association(adata, covariate_key="batch", partition_key="cell_type")
    >>> nmi = out.query("statistic == 'nmi'").set_index("gene_set")["value"]
    >>> bool(nmi["batchy"] > 0.3), bool(nmi["clean"] < 0.05)
    (True, True)
    """
    if score_keys is None and gene_sets is None:
        score_keys = [k for k in adata.obs.columns if str(k).startswith(prefix)]
    elif score_keys is None:
        score_keys = [f"{prefix}{name}" for name in cast(Mapping[str, Sequence[str]], gene_sets)]
    missing = [k for k in score_keys if k not in adata.obs.columns]
    if missing:
        raise KeyError(f"Score columns not found in adata.obs: {missing}. Run metricscape.genesets.score_gene_sets.")

    labels = _covariate(adata, covariate_key)
    partition = _labels(adata, partition_key)
    kwargs = {
        "n_bins": n_bins,
        "n_permutations": n_permutations,
        "min_cells": min_cells,
        "seed": np.random.default_rng(seed),
    }
    rows: list[dict[str, Any]] = []
    for key in score_keys:
        name = str(key).removeprefix(prefix)
        n_genes = len(gene_sets[name]) if gene_sets is not None and name in gene_sets else np.nan
        score = np.asarray(adata.obs[key].values, dtype=float)
        rows += _association_rows(
            name, "query", n_genes, np.nan, score, covariate_key, labels, partition, statistics, **kwargs
        )
    return pd.DataFrame(rows)


def size_matched_floor(
    adata: AnnData,
    sizes: Sequence[int] = DEFAULT_SIZES,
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
    seed: int | None = 0,
    **metric_kwargs: Any,
) -> pd.DataFrame:
    """One-call shortcut for :meth:`GeneSetEvaluation.size_matched_floor <metricscape.genesets.GeneSetEvaluation.size_matched_floor>`.

    Builds a :class:`GeneSetEvaluation` from ``adata``, ``gene_sets`` and the scoring options and runs the
    analysis once. Construct the class directly when the same controls should also serve
    :meth:`GeneSetEvaluation.covariate_association`.

    Parameters
    ----------
    adata
        Annotated data matrix with log-normalised expression and a neighbour graph in ``obsp[graph_key]``.
    sizes, n_random, n_subsets, metric, match, **metric_kwargs
        See :meth:`GeneSetEvaluation.size_matched_floor`.
    gene_sets, score_method, ctrl_size, score_kwargs, layer, graph_key, n_bins, seed
        See :class:`GeneSetEvaluation`. ``gene_sets=None`` computes the control curve only.

    Returns
    -------
    The table of :meth:`GeneSetEvaluation.size_matched_floor`.
    """
    evaluation = GeneSetEvaluation(
        adata,
        gene_sets,
        layer=layer,
        graph_key=graph_key,
        score_method=score_method,
        ctrl_size=ctrl_size,
        score_kwargs=score_kwargs,
        n_bins=n_bins,
        seed=seed,
    )
    return evaluation.size_matched_floor(
        sizes=sizes, n_random=n_random, n_subsets=n_subsets, metric=metric, match=match, **metric_kwargs
    )


def floor_gap(df: pd.DataFrame, match: bool = False) -> pd.DataFrame:
    """Express each gene set's metric value against its size-matched control distribution.

    A raw difference is not comparable across sizes, because both the control mean and its spread change
    with the number of genes. The percentile is the primary readout; the z-score is reported for
    convenience and assumes a roughly symmetric control distribution.

    Parameters
    ----------
    df
        Output of :meth:`GeneSetEvaluation.size_matched_floor`.
    match
        Whether controls were drawn per gene set (``gene_set == f"random:{name}"``) or pooled
        (``gene_set == "random"``, the default).

    Returns
    -------
    One row per gene set and size, with ``value`` (mean over query draws), ``control_mean``,
    ``control_sd``, ``n_control``, ``n_query``, ``percentile`` (fraction of control draws below the query
    mean) and ``z``.

    Notes
    -----
    **percentile** is the fraction of same-size control draws the gene set exceeds, in ``[0, 1]``. 0.5 means
    the set scores like a typical arbitrary gene set of its size; values near 1 mean it exceeds almost all of
    them. Its resolution is ``1 / n_control``, so with 25 draws it cannot distinguish "above every control"
    from "far above every control" — use ``z`` for that, or draw more controls.

    **z** is the distance from the control mean in control standard deviations. It separates sets that all
    reach a percentile of 1 but assumes a roughly symmetric control distribution, and is ``nan`` when the
    controls have no usable spread.

    **value** for a query set is the mean over its subsets at that size. At sizes below the set's length it
    asks whether *any* subset of that many genes carries the signal; a value that is already high at small
    sizes means a few genes carry it, a steady rise means it is spread across the set.
    """
    controls = df[df["kind"] == "control"]
    rows = []
    for (name, size), grp in df[df["kind"] == "query"].groupby(["gene_set", "n_genes"], observed=True):
        key = f"{RANDOM}:{name}" if match else RANDOM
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
