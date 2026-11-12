"""Gene sets: reading, scoring, matched random controls, and their evaluation.

Gene sets are read from scAtlasTb-style configuration files, matched against ``adata.var_names`` with the
same resolution rules the workflow uses, and scored under the workflow's ``gene_score:<set>`` naming
convention, so scores produced here are interchangeable with pipeline output.

:class:`GeneSetEvaluation` is the entry point for evaluating gene sets against random controls; it shares
the expensive control draws between the batch-information and size-matched-floor analyses.
"""

from ._evaluation import (
    DEFAULT_SIZES,
    RANDOM,
    GeneSetEvaluation,
    batch_information,
    floor_gap,
    size_matched_floor,
)
from ._io import match_genes, read_gene_sets
from ._sampling import expression_profile, gene_subsets, matched_random_sets
from ._scoring import SCORE_PREFIX, score_gene_sets, score_values

__all__ = [
    "DEFAULT_SIZES",
    "RANDOM",
    "SCORE_PREFIX",
    "GeneSetEvaluation",
    "batch_information",
    "expression_profile",
    "floor_gap",
    "gene_subsets",
    "match_genes",
    "matched_random_sets",
    "read_gene_sets",
    "score_gene_sets",
    "score_values",
    "size_matched_floor",
]
