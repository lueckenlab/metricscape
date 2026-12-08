"""Random gene sets matched in size and expression profile, and subsets of real gene sets.

These exist because Moran's I of a gene-set score depends strongly on how many genes the set contains:
averaging suppresses gene-level noise, so a larger set converges on whatever component its genes share, which
for an arbitrary set is the generic expression axis. A baseline is therefore only interpretable if it is drawn
at the *same* set size and from genes of comparable expression and detection.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from itertools import combinations
from math import comb
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import pandas as pd

from metricscape._utils import as_rng

from ._match import match_genes

if TYPE_CHECKING:
    from anndata import AnnData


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

    matrix: Any = adata.X if layer is None else adata.layers[layer]
    if hasattr(matrix, "compute"):  # dask
        matrix = matrix.compute()

    if sparse.issparse(matrix):
        sp = cast(Any, matrix)
        mean = np.asarray(sp.mean(axis=0)).ravel()
        detection = np.asarray((sp > 0).mean(axis=0)).ravel()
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
    rng = as_rng(seed)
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
    rng = as_rng(seed)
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
