"""Reading gene sets from scAtlasTb configurations and resolving them against ``var_names``."""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

import yaml

if TYPE_CHECKING:
    from anndata import AnnData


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
