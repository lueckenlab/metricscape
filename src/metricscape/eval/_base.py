"""Shared machinery of the axiom checks: result type, candidate embeddings and score comparisons."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
import pandas as pd
from anndata import AnnData

from metricscape import sim

#: A metric: ``f(adata, use_rep) -> float``, reading the embedding from ``adata.obsm[use_rep]``, batches from
#: ``adata.obs["batch"]`` and labels from ``adata.obs["cell_type"]`` (the convention of
#: :func:`~metricscape.sim.evaluate_datasets`).
Metric = Callable[[AnnData, str], float]

#: Whether a metric scores batch removal or biology conservation.
Kind = Literal["batch", "bio"]

#: Default settings of the simulated datasets the checks run on (see :func:`~metricscape.sim.simulate_dataset`).
DEFAULT_SIM: dict[str, Any] = {"n_cells": 800, "n_batches": 3, "n_dims": 10, "noise": 1.0, "cell_cycle": 1.5}


@dataclass
class CheckResult:
    """Outcome of one axiom check for one metric.

    Parameters
    ----------
    criterion
        Name of the axiom.
    passed
        Whether the metric satisfies the axiom in the recommended version (``None``: not applicable, e.g. a
        batch-only axiom for a biology metric). For descriptive checks (batch weighting) it answers the
        question in the function name.
    violation
        Graded violation in score units for the recommended version (0 = no violation): how much the score
        changes (strong version), how far the method ranking is reversed (weak version) or how far a
        required ordering is missed.
    version
        ``"strong"`` (the score stays the same), ``"weak"`` (the method ranking stays the same) or
        ``"descriptive"``.
    scores
        Long table of all scores computed: ``scenario``, ``candidate``, ``score``.
    violation_strong, violation_weak
        Both versions of the violation, where defined.
    counterexample
        For a failed check: ``{"text": explanation, "scores": table, "datasets": {name: AnnData}}``, a concrete
        scenario that proves the violation.
    """

    criterion: str
    passed: bool | None
    violation: float
    version: str
    scores: pd.DataFrame
    violation_strong: float = np.nan
    violation_weak: float = np.nan
    counterexample: dict[str, Any] | None = field(default=None, repr=False)

    def to_dict(self) -> dict[str, Any]:
        """Summary of the result without the score table and counterexample."""
        return {
            "criterion": self.criterion,
            "passed": self.passed,
            "violation": self.violation,
            "violation_strong": self.violation_strong,
            "violation_weak": self.violation_weak,
            "version": self.version,
        }


def simulate(sim_params: Mapping[str, Any] | None, seed: int | None, **overrides) -> AnnData:
    """Simulated dataset with :data:`~metricscape.eval.DEFAULT_SIM`, updated by ``sim_params`` and ``overrides``.

    The batch imbalance is capped at 80% of the largest Gini coefficient ``n`` batches can have, ``(n - 1) / n``, so
    that no batch is (nearly) empty; the value used is in ``adata.uns["sim_params"]["batch_imbalance"]``.

    Examples
    --------
    >>> import metricscape as ms
    >>> adata = ms.eval.simulate({"n_batches": 2, "batch_imbalance": 0.5}, seed=0)
    >>> adata.uns["sim_params"]["batch_imbalance"], adata.obs["batch"].value_counts().min() > 0
    (0.4, np.True_)
    """
    params = {**DEFAULT_SIM, **(sim_params or {}), **overrides}
    for key in ("n_cells", "n_batches", "n_dims"):
        params[key] = int(round(params[key]))
    max_gini = (params["n_batches"] - 1) / params["n_batches"]
    params["batch_imbalance"] = round(min(float(params.get("batch_imbalance", 0.0)), 0.8 * max_gini), 6)
    return sim.simulate_dataset(**params, seed=seed)


def dense(X) -> np.ndarray:
    """Dense float array."""
    return np.asarray(X.toarray() if hasattr(X, "toarray") else X, dtype=float)


def standard_candidates(adata: AnnData) -> dict[str, np.ndarray]:
    """Surrogate methods of known quality on a simulated dataset.

    Batch removal: ``oracle`` (1) > ``partial`` (0.5) > ``unintegrated`` (0), all with the biology kept.
    Biology conservation: ``oracle`` (1) > ``half_biology`` (0.5) > ``no_biology`` (0), all fully integrated.
    """
    return {
        "oracle": sim.integrate(adata),
        "partial": sim.integrate(adata, 0.5),
        "unintegrated": dense(adata.X),
        "half_biology": sim.knob_embedding(adata, bio_signal=0.5, batch_removal=1.0),
        "no_biology": sim.knob_embedding(adata, bio_signal=0.0, batch_removal=1.0),
    }


def diverse_candidates(adata: AnnData, seed: int | None = 0) -> dict[str, np.ndarray]:
    """Surrogate methods that fail in different ways, for checks that look for reversals of the ranking.

    A ranking can only flip between methods whose errors differ in kind, for example a small global offset of
    every batch versus one batch left unintegrated, or lost within-type structure versus lost arrangement of
    the types. The set holds the oracle, two levels of incomplete batch removal (``integration_0.8``,
    ``integration_0.6``), two levels of lost biology (``biology_0.8``, ``biology_0.6``), the oracle with the
    smallest batch left unintegrated (``smallest_batch_left``), partial overcorrection (``overcorrected``,
    :func:`~metricscape.sim.overcorrect` with strength 0.7), scrambled positions of the cell types
    (``drift_islands``) and the oracle with extra noise (``noisy``).

    Examples
    --------
    >>> import metricscape as ms
    >>> adata = ms.sim.simulate_dataset(n_cells=200)
    >>> list(ms.eval.diverse_candidates(adata))[:3]
    ['oracle', 'integration_0.8', 'integration_0.6']
    """
    batch = adata.obs["batch"].astype(str)
    smallest = batch.value_counts().idxmin()
    oracle = sim.integrate(adata)
    noise = float(adata.uns.get("sim_params", {}).get("noise", 1.0))
    return {
        "oracle": oracle,
        "integration_0.8": sim.integrate(adata, 0.8),
        "integration_0.6": sim.integrate(adata, 0.6),
        "biology_0.8": sim.knob_embedding(adata, bio_signal=0.8, batch_removal=1.0),
        "biology_0.6": sim.knob_embedding(adata, bio_signal=0.6, batch_removal=1.0),
        "smallest_batch_left": sim.integrate(adata, batches=[b for b in batch.unique() if b != smallest]),
        "overcorrected": sim.overcorrect(adata, strength=0.7),
        "drift_islands": sim.drift_islands(adata, seed=seed),
        "noisy": oracle + np.random.default_rng(seed).normal(0.0, noise, oracle.shape),
    }


def score(adata: AnnData, metric: Metric, candidates: Mapping[str, Any]) -> pd.Series:
    """Store each candidate embedding in ``adata.obsm["X_<name>"]`` and score it with ``metric``."""
    out = {}
    for name, emb in candidates.items():
        key = f"X_{name}"
        adata.obsm[key] = dense(emb(adata) if callable(emb) else emb)
        out[name] = float(metric(adata, key))
    return pd.Series(out, name="score")


def long(**scenarios: pd.Series) -> pd.DataFrame:
    """Long score table from ``scenario name -> scores per candidate``."""
    return pd.concat(
        [s.rename_axis("candidate").reset_index().assign(scenario=k) for k, s in scenarios.items()], ignore_index=True
    )[["scenario", "candidate", "score"]]


def strong_violation(before: pd.Series, after: pd.Series) -> tuple[float, str]:
    """Largest score change between two scenarios, and the candidate where it happens."""
    diff = (after - before).abs()
    return float(diff.max()), str(diff.idxmax())


def weak_violation(before: pd.Series, after: pd.Series, tol: float) -> tuple[float, tuple[str, str] | None]:
    """Largest reversal of a clear method ordering (``before`` margin > ``tol``) between two scenarios."""
    worst, pair = 0.0, None
    for a in before.index:
        for b in before.index:
            if before[a] - before[b] > tol:
                reversal = after[b] - after[a]
                if reversal > worst:
                    worst, pair = float(reversal), (a, b)
    return worst, pair


def invariance_result(
    criterion: str,
    before: pd.Series,
    after: pd.Series,
    version: str,
    tol: float,
    what: str,
    datasets: Mapping[str, AnnData] | None,
    labels: tuple[str, str] = ("before", "after"),
) -> CheckResult:
    """Result of a before/after invariance check, with a counterexample if it fails."""
    v_strong, cand = strong_violation(before, after)
    v_weak, pair = weak_violation(before, after, tol)
    violation = v_strong if version == "strong" else v_weak
    passed = violation <= tol
    scores = long(**{labels[0]: before, labels[1]: after})
    counterexample = None
    if not passed:
        if version == "strong":
            text = f"{what}: the score of '{cand}' changes from {before[cand]:.3f} to {after[cand]:.3f}."
        else:
            a, b = pair  # type: ignore[misc]
            text = (
                f"{what}: '{a}' scores above '{b}' before ({before[a]:.3f} > {before[b]:.3f}) "
                f"but below after ({after[a]:.3f} < {after[b]:.3f})."
            )
        counterexample = {"text": text, "scores": scores, "datasets": dict(datasets or {})}
    return CheckResult(criterion, passed, violation, version, scores, v_strong, v_weak, counterexample)


def not_applicable(criterion: str, version: str) -> CheckResult:
    """Result for an axiom that does not apply to the metric's kind."""
    return CheckResult(criterion, None, np.nan, version, pd.DataFrame(columns=["scenario", "candidate", "score"]))
