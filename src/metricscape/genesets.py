"""Gene-set definitions, scoring, and matched random controls.

Gene sets are read from scAtlasTb-style configuration files, matched against ``adata.var_names`` with the
same resolution rules the workflow uses, and scored with :func:`scanpy.tl.score_genes` under the workflow's
``gene_score:<set>`` naming convention, so scores produced here are interchangeable with pipeline output.

The matched-control helpers exist because Moran's I of a gene-set score depends strongly on how many genes
the set contains: averaging suppresses gene-level noise, so a larger set converges on whatever component its
genes share, which for an arbitrary set is the generic expression axis. A baseline is therefore only
interpretable if it is drawn at the *same* set size and from genes of comparable expression and detection.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping, Sequence
from itertools import combinations
from math import comb
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
import yaml

if TYPE_CHECKING:
    from anndata import AnnData

#: ``adata.obs`` prefix the scAtlasTb metrics module expects for gene-set scores.
SCORE_PREFIX = "gene_score:"


def _rng(seed: int | np.random.Generator | None) -> np.random.Generator:
    return seed if isinstance(seed, np.random.Generator) else np.random.default_rng(seed)


def _flatten(node: Any, path: tuple[str, ...], out: dict[str, list[str]], sep: str) -> None:
    """Collect every leaf list of gene names under ``node`` into ``out``."""
    if isinstance(node, Mapping):
        for key, child in node.items():
            _flatten(child, (*path, str(key)), out, sep)
    elif isinstance(node, str):
        out[sep.join(path)] = [node]
    elif isinstance(node, Iterable):
        out[sep.join(path)] = [str(g) for g in node]


def read_gene_sets(
    path: str | Path,
    key: str | None = "MARKER_GENES",
    collection: str | None = None,
    sep: str = "/",
) -> dict[str, list[str]]:
    """Read gene sets from a scAtlasTb-style yaml configuration.

    The workflow nests marker genes as ``MARKER_GENES: {collection: {set_name: [genes]}}``; flat
    ``{set_name: [genes]}`` files are also accepted. Nested levels below ``key`` are flattened into
    ``collection<sep>set_name`` names unless a single ``collection`` is requested.

    Parameters
    ----------
    path
        Path to the yaml file.
    key
        Top-level key holding the gene sets. Use ``None`` to treat the whole document as gene sets.
    collection
        If given, return only this collection's sets, with the collection prefix dropped.
    sep
        Separator joining nested level names.

    Returns
    -------
    Mapping of set name to gene list, in file order.

    Examples
    --------
    >>> import pathlib, tempfile
    >>> import metricscape as ms
    >>> import yaml
    >>> path = pathlib.Path(tempfile.mkdtemp()) / "gene_sets.yaml"
    >>> sets = {"MARKER_GENES": {"blood": {"T cell": ["CD3D", "CD3E"], "B cell": ["MS4A1"]}}}
    >>> _ = path.write_text(yaml.safe_dump(sets, sort_keys=False))
    >>> ms.genesets.read_gene_sets(path)
    {'blood/T cell': ['CD3D', 'CD3E'], 'blood/B cell': ['MS4A1']}
    >>> ms.genesets.read_gene_sets(path, collection="blood")
    {'T cell': ['CD3D', 'CD3E'], 'B cell': ['MS4A1']}
    """
    with Path(path).open() as handle:
        doc = yaml.safe_load(handle) or {}

    node = doc if key is None else doc.get(key, {})
    if collection is not None:
        node = node.get(collection, {})

    out: dict[str, list[str]] = {}
    _flatten(node, (), out, sep)
    return out


def match_genes(adata: AnnData, gene_list: Sequence[str], fuzzy: bool = True) -> list[str]:
    """Resolve gene names against ``adata.var_names``.

    Reimplements the resolution rule used by the scAtlasTb metrics module: names present in
    ``var_names`` are kept as-is, and names that are absent are treated as substring patterns so that
    family prefixes (``IGHV``, ``HLA-``) expand to the matching variables.

    Parameters
    ----------
    adata
        Annotated data matrix.
    gene_list
        Requested gene names or substring patterns.
    fuzzy
        Whether absent names fall back to substring matching. Set ``False`` for exact matching only.

    Returns
    -------
    Resolved gene names present in ``adata.var_names``.

    Examples
    --------
    >>> import anndata as ad, numpy as np, pandas as pd
    >>> import metricscape as ms
    >>> adata = ad.AnnData(np.zeros((2, 3)), var=pd.DataFrame(index=["CD3D", "IGHV1-2", "IGHV3-7"]))
    >>> ms.genesets.match_genes(adata, ["CD3D", "IGHV"])
    ['CD3D', 'IGHV1-2', 'IGHV3-7']
    >>> ms.genesets.match_genes(adata, ["CD3D", "IGHV"], fuzzy=False)
    ['CD3D']
    """
    var_names = adata.var_names.astype(str)
    present = [g for g in gene_list if g in set(var_names)]
    if not fuzzy:
        return present

    missing = [str(g) for g in gene_list if g not in set(var_names)]
    if missing:
        mask = var_names.str.contains(pat="|".join(re.escape(g) for g in missing))
        present = present + [g for g in var_names[mask].tolist() if g not in present]
    return present


def score_gene_sets(
    adata: AnnData,
    gene_sets: Mapping[str, Sequence[str]],
    ctrl_size: int = 50,
    prefix: str = SCORE_PREFIX,
    fuzzy: bool = True,
    use_raw: bool = False,
    layer: str | None = None,
    **kwargs: Any,
) -> list[str]:
    """Score gene sets into ``adata.obs`` under the workflow's naming convention.

    Each set is scored with :func:`scanpy.tl.score_genes` and written to ``adata.obs[f"{prefix}{name}"]``,
    which is the key the scAtlasTb metrics module reads.

    ``use_raw`` defaults to ``False``, unlike :func:`scanpy.tl.score_genes`, which scores ``adata.raw``
    whenever that slot exists. Many stored objects keep raw counts there, and scoring those instead of
    log-normalised expression produces a score dominated by sequencing depth — which then looks like a
    strong batch effect in every signature. Pass ``use_raw=True`` only if ``raw`` really holds the matrix
    you mean to score.

    Parameters
    ----------
    adata
        Annotated data matrix with log-normalised expression in ``X``.
    gene_sets
        Mapping of set name to gene names.
    ctrl_size
        Number of reference genes per expression bin, passed to :func:`scanpy.tl.score_genes`.
    prefix
        ``obs`` key prefix.
    fuzzy
        Passed to :func:`match_genes`.
    use_raw
        Whether to score ``adata.raw``. Defaults to ``False``; see above.
    layer
        Layer to score. ``None`` uses ``adata.X``.
    **kwargs
        Forwarded to :func:`scanpy.tl.score_genes`.

    Returns
    -------
    The ``obs`` keys written, in input order. Sets that resolve to no genes are skipped.
    """
    import scanpy as sc

    written: list[str] = []
    for name, genes in gene_sets.items():
        resolved = match_genes(adata, genes, fuzzy=fuzzy)
        if not resolved:
            continue
        score_name = f"{prefix}{name}"
        sc.tl.score_genes(
            adata,
            gene_list=resolved,
            ctrl_size=ctrl_size,
            score_name=score_name,
            use_raw=use_raw,
            layer=layer,
            **kwargs,
        )
        written.append(score_name)
    return written


def expression_profile(adata: AnnData, layer: str | None = None, n_bins: int = 25) -> pd.DataFrame:
    """Summarise each gene by mean expression, detection rate, and a joint quantile bin.

    The bin is what the matched-control sampler draws within, so that a control set has the same
    expression and detection profile as the set it is matched to.

    Parameters
    ----------
    adata
        Annotated data matrix.
    layer
        Layer to summarise. ``None`` uses ``adata.X``.
    n_bins
        Number of quantile bins over mean expression. Detection rate is binned into four strata within
        each expression bin.

    Returns
    -------
    Table indexed by ``var_names`` with columns ``mean``, ``detection`` and ``bin``.
    """
    from scipy import sparse

    matrix = adata.X if layer is None else adata.layers[layer]
    if hasattr(matrix, "compute"):  # dask
        matrix = matrix.compute()

    if sparse.issparse(matrix):
        mean = np.asarray(matrix.mean(axis=0)).ravel()
        detection = np.asarray((matrix > 0).mean(axis=0)).ravel()
    else:
        matrix = np.asarray(matrix)
        mean = matrix.mean(axis=0)
        detection = (matrix > 0).mean(axis=0)

    profile = pd.DataFrame({"mean": mean, "detection": detection}, index=adata.var_names.astype(str))
    expr_bin = pd.qcut(profile["mean"].rank(method="first"), q=min(n_bins, len(profile)), labels=False)
    det_bin = profile.groupby(expr_bin, observed=True)["detection"].transform(
        lambda s: pd.qcut(s.rank(method="first"), q=min(4, max(1, s.size)), labels=False)
    )
    profile["bin"] = expr_bin.astype(int).astype(str) + "_" + det_bin.fillna(0).astype(int).astype(str)
    return profile


def matched_random_sets(
    adata: AnnData,
    size: int,
    n_sets: int,
    template: Sequence[str] | None = None,
    exclude: Iterable[str] = (),
    profile: pd.DataFrame | None = None,
    n_bins: int = 25,
    seed: int | np.random.Generator | None = None,
    **kwargs: Any,
) -> list[list[str]]:
    """Draw random gene sets of a fixed size, optionally matched to a template's expression profile.

    Without a ``template`` this is a uniform draw from eligible genes. With one, genes are drawn bin by
    bin so that the control set has the same mean-expression and detection composition as the template —
    necessary because unmatched random genes are systematically lower-expressed than marker genes, which
    puts the baseline below where it belongs.

    Parameters
    ----------
    adata
        Annotated data matrix.
    size
        Number of genes per drawn set.
    n_sets
        Number of sets to draw.
    template
        Gene list whose expression profile the draws should match. ``None`` draws uniformly.
    exclude
        Genes never to draw (typically the union of all query gene sets).
    profile
        Precomputed :func:`expression_profile` output, to avoid recomputing it per call.
    n_bins
        Passed to :func:`expression_profile` when ``profile`` is not given.
    seed
        Random seed or generator.
    **kwargs
        Forwarded to :func:`expression_profile`.

    Returns
    -------
    ``n_sets`` lists of gene names, each of length ``size`` (or fewer if the eligible pool is smaller).
    """
    rng = _rng(seed)
    if profile is None:
        profile = expression_profile(adata, n_bins=n_bins, **kwargs)

    blocked = set(exclude) | set(template or ())
    pool = profile.loc[~profile.index.isin(blocked)]
    if pool.empty:
        return [[] for _ in range(n_sets)]

    if template is None:
        k = min(size, len(pool))
        return [list(rng.choice(pool.index.to_numpy(), size=k, replace=False)) for _ in range(n_sets)]

    resolved = [g for g in match_genes(adata, list(template)) if g in profile.index]
    wanted = profile.loc[resolved, "bin"].value_counts()
    if size != len(resolved) and len(resolved):  # rescale the profile to the requested size
        wanted = (wanted / len(resolved) * size).round().astype(int)

    # A template occupying extreme bins may be the only occupant of them — once the template genes are
    # excluded those bins are empty, so a missing bin falls back to the nearest one in mean expression
    # rather than to a uniform draw, which would silently undo the matching.
    bin_means = profile.groupby("bin", observed=True)["mean"].mean()
    by_bin = {b: grp.index.to_numpy() for b, grp in pool.groupby("bin", observed=True)}
    pool_bins = list(by_bin)
    pool_bin_means = np.array([bin_means[b] for b in pool_bins])

    draws: list[list[str]] = []
    for _ in range(n_sets):
        picked: list[str] = []
        used: set[str] = set()
        for bin_name, count in wanted.items():
            remaining = int(count)
            order = np.argsort(np.abs(pool_bin_means - bin_means.get(bin_name, np.nan)))
            for idx in order:
                if remaining <= 0:
                    break
                candidates = np.array([g for g in by_bin[pool_bins[idx]] if g not in used], dtype=object)
                k = min(remaining, len(candidates))
                if k:
                    chosen = rng.choice(candidates, size=k, replace=False).tolist()
                    picked.extend(chosen)
                    used.update(chosen)
                    remaining -= k
        if len(picked) < size:  # last resort when the whole pool is smaller than the request
            spare = pool.index.difference(picked).to_numpy()
            k = min(size - len(picked), len(spare))
            if k:
                picked.extend(rng.choice(spare, size=k, replace=False).tolist())
        draws.append(picked[:size])
    return draws


def gene_subsets(
    gene_list: Sequence[str],
    size: int,
    n_subsets: int,
    seed: int | np.random.Generator | None = None,
) -> list[list[str]]:
    """Enumerate or sample distinct subsets of a gene set, to put it on the same size axis as its control.

    When the set is small enough that there are no more than ``n_subsets`` combinations of ``size`` genes,
    **all** of them are returned; otherwise ``n_subsets`` distinct subsets are sampled without replacement.
    Either way no subset is repeated, so the spread across subsets is not inflated by duplicates.

    That spread means something different from the spread of the random controls. Subsets are drawn from a
    fixed pool of ``len(gene_list)`` genes, so they measure how unevenly the signal is distributed *within*
    the set, and the spread necessarily shrinks as ``size`` approaches the set length and is exactly zero
    when they are equal. It is not a sampling error and is not comparable to the control band.

    Parameters
    ----------
    gene_list
        The gene set to subsample.
    size
        Subset size. Sizes at or above ``len(gene_list)`` return the full set once.
    n_subsets
        Maximum number of subsets. Fewer are returned when the set admits fewer combinations.
    seed
        Random seed or generator.

    Returns
    -------
    Lists of gene names, all distinct.

    Examples
    --------
    >>> import metricscape as ms
    >>> ms.genesets.gene_subsets(["A", "B", "C"], size=3, n_subsets=4)
    [['A', 'B', 'C']]

    Four genes taken two at a time is six combinations, so all six are returned despite asking for 50:

    >>> len(ms.genesets.gene_subsets(["A", "B", "C", "D"], size=2, n_subsets=50))
    6
    """
    rng = _rng(seed)
    genes = list(gene_list)
    if size >= len(genes):
        return [genes]

    if comb(len(genes), size) <= n_subsets:
        return [list(c) for c in combinations(genes, size)]

    seen: set[frozenset[str]] = set()
    draws: list[list[str]] = []
    while len(draws) < n_subsets:
        pick = list(rng.choice(genes, size=size, replace=False))
        key = frozenset(pick)
        if key not in seen:
            seen.add(key)
            draws.append(pick)
    return draws
