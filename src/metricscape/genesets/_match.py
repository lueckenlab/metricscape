"""Resolving gene names against ``var_names`` with the scAtlasTb workflow's rules."""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from anndata import AnnData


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
