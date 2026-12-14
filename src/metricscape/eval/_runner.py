"""Run all axiom checks for many metrics over many random simulations and summarise how badly they fail."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any, Literal

import numpy as np
import pandas as pd
from anndata import AnnData

from metricscape.sim import SearchSpace

from . import _checks as C
from ._base import CheckResult, Kind, Metric

#: Axiom name -> check function (neutrality is left out: it holds by construction for label-based metrics).
CHECKS: dict[str, Callable[..., CheckResult]] = {
    "anonymity": C.is_anonymous,
    "label_clones": C.is_independent_of_label_clones,
    "batch_clones": C.is_independent_of_batch_clones,
    "symmetry": C.is_symmetric,
    "homogeneity": C.is_homogeneous,
    "iia": C.is_iia,
    "consistency": C.is_consistent,
    "monotonicity": C.is_monotonic,
    "pareto": C.is_pareto,
    "global_structure": C.is_sensitive_to_global_structure,
    "isometry": C.is_isometry_invariant,
    "scale": C.is_scale_invariant,
    "dimension": C.is_dimension_robust,
    "density": C.is_density_robust,
    "hyperparameters": C.is_hyperparameter_robust,
    "batch_weighting": C.is_batch_weighted,
}

#: Default random scenarios for :func:`run_checks` (ranges of :func:`~metricscape.sim.simulate_dataset` settings).
DEFAULT_SPACE = SearchSpace(
    {
        "n_cells": (500, 1200),
        "n_batches": (2, 4),
        "batch_imbalance": (0.0, 0.5),
        "noise": (0.7, 1.3),
        "batch_effect": (0.5, 1.5),
    }
)


def run_checks(
    metrics: Mapping[str, Metric],
    kinds: Mapping[str, Kind],
    checks: Sequence[str] | None = None,
    n_sims: int = 10,
    seed: int = 0,
    space: SearchSpace | pd.DataFrame | None = None,
    hyperparameters: Mapping[str, tuple[Callable[[Any], Metric], Sequence[Any]]] | None = None,
    tol: float = 0.02,
    keep_counterexamples: bool = True,
    progress: bool = False,
    on_error: Literal["raise", "record"] = "raise",
) -> tuple[pd.DataFrame, dict[tuple[str, str], CheckResult]]:
    """Run axiom checks for every metric on ``n_sims`` random simulated scenarios.

    Parameters
    ----------
    metrics
        Mapping metric id -> ``f(adata, use_rep) -> float``.
    kinds
        Mapping metric id -> ``"batch"`` or ``"bio"``.
    checks
        Axiom names (keys of :data:`~metricscape.eval.CHECKS`); default: all.
    n_sims
        Number of random scenarios.
    seed
        Base seed; scenario ``i`` uses ``seed + i``.
    space
        Scenario ranges (a :class:`~metricscape.sim.SearchSpace`, sampled ``n_sims`` times) or a table of
        scenarios; default :data:`DEFAULT_SPACE`.
    hyperparameters
        Mapping metric id -> ``(factory, settings)`` for the hyperparameter check; metrics without an entry are
        treated as parameter-free (perfectly robust).
    tol
        Tolerance passed to every check (the symmetry check uses ``max(tol, 0.05)``).
    keep_counterexamples
        Keep the first failing result (with its datasets) per ``(metric, axiom)``.
    progress
        Print one line per scenario.
    on_error
        ``"raise"`` stops at the first error of a metric; ``"record"`` keeps going and stores the message in the
        ``error`` column (``passed`` is then missing).

    Returns
    -------
    A long table with one row per ``(sim, metric, criterion)`` (``passed``, ``violation``, ``violation_strong``,
    ``violation_weak``, ``version`` and the scenario settings), and the counterexamples keyed by
    ``(metric, criterion)``.

    Examples
    --------
    >>> import metricscape as ms
    >>> results, examples = ms.eval.run_checks(
    ...     {"mixing": ms.eval.toy_batch_mixing}, {"mixing": "batch"}, checks=["isometry", "symmetry"], n_sims=2
    ... )
    >>> results[["sim", "metric", "criterion", "passed"]]
       sim  metric  criterion  passed
    0    0  mixing   isometry    True
    1    0  mixing   symmetry   False
    2    1  mixing   isometry    True
    3    1  mixing   symmetry   False
    >>> sorted(examples)
    [('mixing', 'symmetry')]
    """
    checks = list(CHECKS) if checks is None else list(checks)
    if space is None:
        space = DEFAULT_SPACE
    scenarios = space.sample(n_sims, seed=seed) if isinstance(space, SearchSpace) else space.reset_index(drop=True)
    hyperparameters = dict(hyperparameters or {})
    rows: list[dict[str, Any]] = []
    examples: dict[tuple[str, str], CheckResult] = {}
    for i, (_, scenario) in enumerate(scenarios.iterrows()):
        params = {
            str(k): (int(round(v)) if k in ("n_cells", "n_batches", "n_dims") else float(v))
            for k, v in scenario.items()
        }
        for metric_id, metric in metrics.items():
            for criterion in checks:
                fn = CHECKS[criterion]
                kw: dict[str, Any] = {"sim_params": params, "seed": seed + i, "keep_data": keep_counterexamples}
                kw["tol"] = max(tol, 0.05) if criterion == "symmetry" else tol
                if criterion == "batch_weighting":
                    kw.pop("tol")
                try:
                    if criterion == "hyperparameters":
                        factory, settings = hyperparameters.get(metric_id, (None, ()))
                        res = fn(factory, settings, kinds[metric_id], **kw)
                    else:
                        res = fn(metric, kinds[metric_id], **kw)
                except Exception as err:
                    if on_error == "raise":
                        raise
                    rows.append({"sim": i, "metric": metric_id, "criterion": criterion, "error": repr(err), **params})
                    continue
                text = res.counterexample["text"] if res.counterexample else None
                rows.append({"sim": i, "metric": metric_id, **res.to_dict(), "counterexample": text, **params})
                if keep_counterexamples and res.passed is False and (metric_id, criterion) not in examples:
                    examples[(metric_id, criterion)] = res
        if progress:
            print(f"scenario {i + 1}/{len(scenarios)} done")
    return pd.DataFrame(rows), examples


def summarize(results: pd.DataFrame) -> pd.DataFrame:
    """Failure rate and mean / median / maximum violation per metric and axiom (descriptive checks excluded).

    Examples
    --------
    >>> import pandas as pd
    >>> import metricscape as ms
    >>> res = pd.DataFrame(
    ...     {
    ...         "metric": ["m"] * 3,
    ...         "criterion": ["scale"] * 3,
    ...         "passed": [True, False, False],
    ...         "violation": [0.0, 0.1, 0.3],
    ...         "version": ["strong"] * 3,
    ...     }
    ... )
    >>> ms.eval.summarize(res)[["metric", "criterion", "failure_rate", "max_violation"]].round(3)
      metric criterion  failure_rate  max_violation
    0      m     scale         0.667            0.3
    """
    results = results.assign(**{c: np.nan for c in ("passed", "violation", "version") if c not in results})
    df = results[results["passed"].notna() & (results["version"] != "descriptive")].copy()
    df["failed"] = ~df["passed"].astype(bool)
    return (
        df.groupby(["metric", "criterion"], sort=False)
        .agg(
            n=("failed", "size"),
            failure_rate=("failed", "mean"),
            mean_violation=("violation", "mean"),
            median_violation=("violation", "median"),
            max_violation=("violation", "max"),
        )
        .reset_index()
    )


def _knn(X: np.ndarray, k: int) -> np.ndarray:
    from sklearn.neighbors import NearestNeighbors  # type: ignore[import-untyped]

    k = min(k + 1, len(X))
    return NearestNeighbors(n_neighbors=k).fit(X).kneighbors(X, return_distance=False)[:, 1:]


def toy_batch_mixing(adata: AnnData, use_rep: str, k: int = 15) -> float:
    """Toy batch metric: fraction of each cell's ``k`` nearest neighbours that come from another batch.

    Examples
    --------
    >>> import metricscape as ms
    >>> adata = ms.sim.simulate_dataset(n_cells=300)
    >>> adata.obsm["X_oracle"] = ms.sim.integrate(adata)
    >>> round(ms.eval.toy_batch_mixing(adata, "X_oracle"), 2)
    0.5
    """
    batch = adata.obs["batch"].to_numpy()
    nn = _knn(np.asarray(adata.obsm[use_rep], dtype=float), k)
    return float((batch[nn] != batch[:, None]).mean())


def toy_label_purity(adata: AnnData, use_rep: str, k: int = 15) -> float:
    """Toy biology metric: fraction of each cell's ``k`` nearest neighbours with the same cell type.

    Examples
    --------
    >>> import metricscape as ms
    >>> adata = ms.sim.simulate_dataset(n_cells=300)
    >>> adata.obsm["X_oracle"] = ms.sim.integrate(adata)
    >>> round(ms.eval.toy_label_purity(adata, "X_oracle"), 2)
    1.0
    """
    labels = adata.obs["cell_type"].to_numpy()
    nn = _knn(np.asarray(adata.obsm[use_rep], dtype=float), k)
    return float((labels[nn] == labels[:, None]).mean())
