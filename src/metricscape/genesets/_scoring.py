"""Scoring gene sets per cell.

Scores are computed with :func:`scanpy.tl.score_genes` under the scAtlasTb workflow's ``gene_score:<set>``
naming convention, so scores produced here are interchangeable with pipeline output.
"""

from __future__ import annotations

import warnings
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any, Literal, cast

import numpy as np

from ._match import match_genes

if TYPE_CHECKING:
    from anndata import AnnData

#: ``adata.obs`` prefix the scAtlasTb metrics module expects for gene-set scores.
SCORE_PREFIX = "gene_score:"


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


#: Temporary ``obs`` column used while scoring with :func:`score_values`; removed again afterwards.
_TMP_SCORE = "_metricscape_tmp_score"


def score_values(
    adata: AnnData,
    genes: Sequence[str],
    method: Literal["score_genes", "mean"] = "score_genes",
    ctrl_size: int = 50,
    layer: str | None = None,
    score_kwargs: Mapping[str, Any] | None = None,
) -> np.ndarray:
    """Score one gene list to a per-cell vector without keeping it in ``adata.obs``.

    This is the scorer behind the random-baseline analyses, which score many throwaway gene lists.
    ``score_genes`` needs the full variable set to pick its reference bins, so it is run on ``adata`` itself
    via a temporary ``obs`` column that is removed again — copying the object once per draw would dominate
    the runtime of a size sweep. Unlike :func:`score_gene_sets`, ``genes`` are used as given, not resolved.

    Parameters
    ----------
    adata
        Annotated data matrix with log-normalised expression in ``X`` (or ``layer``).
    genes
        Gene names present in ``adata.var_names``.
    method
        ``"score_genes"`` uses :func:`scanpy.tl.score_genes`, matching the workflow. ``"mean"`` takes the
        mean of the set's expression and is much cheaper for large sweeps.
    ctrl_size
        Reference genes per bin for :func:`scanpy.tl.score_genes`.
    layer
        Layer to score. ``None`` uses ``adata.X``.
    score_kwargs
        Extra keyword arguments for :func:`scanpy.tl.score_genes`.

    Returns
    -------
    One value per cell. All ``nan`` when ``genes`` is empty or :func:`scanpy.tl.score_genes` fails; the
    failure is reported as a :class:`RuntimeWarning` so that one unscoreable draw does not abort a sweep.

    Examples
    --------
    >>> import anndata as ad, numpy as np
    >>> import metricscape as ms
    >>> adata = ad.AnnData(np.arange(6, dtype=float).reshape(2, 3))
    >>> adata.var_names = ["a", "b", "c"]
    >>> ms.genesets.score_values(adata, ["a", "c"], method="mean")
    array([1., 4.])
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
            warnings.warn(f"score_genes failed for a draw of {len(genes)} genes: {err}", RuntimeWarning, stacklevel=2)
            return np.full(adata.n_obs, np.nan)
        finally:
            obs = cast(Any, adata.obs)
            if _TMP_SCORE in obs:
                del obs[_TMP_SCORE]

    matrix: Any = adata[:, list(genes)].X if layer is None else adata[:, list(genes)].layers[layer]
    if hasattr(matrix, "compute"):
        matrix = matrix.compute()
    if sparse.issparse(matrix):
        return np.asarray(cast(Any, matrix).mean(axis=1)).ravel()
    return np.asarray(matrix).mean(axis=1)
