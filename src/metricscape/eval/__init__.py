"""Axiom checks for metrics: does a metric satisfy a desirable property, and how badly does it fail?

One ``is_<criterion>`` function per property (see ``docs/social_choice_axioms_sc.md``). Each runs on simulated
datasets with known ground truth, returns a :class:`CheckResult` with a graded violation and, if the metric
fails, a counterexample. :func:`run_checks` repeats all checks over random scenarios and :func:`summarize`
turns the results into failure rates and violation distributions.
"""

from . import _base, _runner
from ._base import CheckResult, Kind, Metric, diverse_candidates, score, simulate, standard_candidates
from ._checks import (
    is_anonymous,
    is_batch_weighted,
    is_consistent,
    is_density_robust,
    is_dimension_robust,
    is_homogeneous,
    is_hyperparameter_robust,
    is_iia,
    is_independent_of_batch_clones,
    is_independent_of_label_clones,
    is_isometry_invariant,
    is_monotonic,
    is_pareto,
    is_scale_invariant,
    is_sensitive_to_global_structure,
    is_symmetric,
)
from ._runner import DEFAULT_SPACE, run_checks, summarize, toy_batch_mixing, toy_label_purity

#: The axiom checks :func:`~metricscape.eval.run_checks` runs, by name (``"anonymity"``, ``"label_clones"``, ...).
CHECKS = _runner.CHECKS

#: Default settings of the simulated datasets the checks run on (see :func:`~metricscape.sim.simulate_dataset`).
DEFAULT_SIM = _base.DEFAULT_SIM

__all__ = [
    "CHECKS",
    "DEFAULT_SIM",
    "DEFAULT_SPACE",
    "CheckResult",
    "Kind",
    "Metric",
    "is_anonymous",
    "is_batch_weighted",
    "is_consistent",
    "is_density_robust",
    "is_dimension_robust",
    "is_homogeneous",
    "is_hyperparameter_robust",
    "is_iia",
    "is_independent_of_batch_clones",
    "is_independent_of_label_clones",
    "is_isometry_invariant",
    "is_monotonic",
    "is_pareto",
    "is_scale_invariant",
    "is_sensitive_to_global_structure",
    "is_symmetric",
    "diverse_candidates",
    "run_checks",
    "score",
    "simulate",
    "standard_candidates",
    "summarize",
    "toy_batch_mixing",
    "toy_label_purity",
]
