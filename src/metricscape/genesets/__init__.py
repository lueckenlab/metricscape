"""Gene sets: resolution, scoring, matched random controls, and their evaluation.

Gene sets read with :func:`metricscape.io.read_gene_sets` are matched against ``adata.var_names`` with the
same resolution rules the workflow uses, and scored under the workflow's ``gene_score:<set>`` naming
convention, so scores produced here are interchangeable with pipeline output.

:class:`GeneSetEvaluation` is the entry point for evaluating gene sets against random controls; it shares
the expensive control draws between the covariate-association and size-matched-floor analyses.
"""

from . import _evaluation, _scoring
from ._composition import top_cluster_composition
from ._evaluation import (
    GeneSetEvaluation,
    covariate_association,
    floor_gap,
    size_matched_floor,
)
from ._match import match_genes
from ._sampling import expression_profile, gene_subsets, matched_random_sets
from ._scoring import score_gene_sets, score_values

# Re-bound here with docstrings: Sphinx reads ``#:`` comments only from the module that defines a name.
SCORE_PREFIX: str = _scoring.SCORE_PREFIX
"""``adata.obs`` prefix the scAtlasTb metrics module expects for gene-set scores."""

RANDOM: str = _evaluation.RANDOM
"""Label of the pooled control group in result tables; per-set groups are ``f"{RANDOM}:{name}"``."""

DEFAULT_SIZES: tuple[int, ...] = _evaluation.DEFAULT_SIZES
"""Default gene-set sizes for :meth:`~metricscape.genesets.GeneSetEvaluation.size_matched_floor`."""

__all__ = [
    "DEFAULT_SIZES",
    "RANDOM",
    "SCORE_PREFIX",
    "GeneSetEvaluation",
    "covariate_association",
    "expression_profile",
    "floor_gap",
    "gene_subsets",
    "match_genes",
    "matched_random_sets",
    "score_gene_sets",
    "score_values",
    "size_matched_floor",
    "top_cluster_composition",
]
