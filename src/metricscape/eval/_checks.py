"""Axiom checks: one ``is_<criterion>`` function per desirable metric property.

Every check simulates datasets with known ground truth (:func:`~metricscape.sim.simulate_dataset`), builds
surrogate methods of known quality, perturbs the dataset or the embeddings as the axiom prescribes and compares
the metric's scores. It returns a :class:`~metricscape.eval.CheckResult` with a graded violation and, if the
metric fails, a counterexample.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd

from metricscape import sim

from ._base import (
    CheckResult,
    Kind,
    Metric,
    dense,
    diverse_candidates,
    invariance_result,
    long,
    not_applicable,
    score,
    simulate,
    standard_candidates,
    weak_violation,
)

SimParams = Mapping[str, Any] | None


def _keep(keep_data: bool, **datasets):
    return datasets if keep_data else None


# --- annotation invariance -----------------------------------------------------------------------


def is_anonymous(
    metric: Metric,
    kind: Kind = "batch",
    *,
    sim_params: SimParams = None,
    tol: float = 0.02,
    seed: int = 0,
    keep_data: bool = True,
) -> CheckResult:
    """Anonymity: reordering the cells does not change the score (strong version).

    Parameters
    ----------
    metric
        ``f(adata, use_rep) -> float``.
    kind
        ``"batch"`` or ``"bio"`` (the axiom applies to both).
    sim_params
        Settings for :func:`~metricscape.sim.simulate_dataset` (updating :data:`~metricscape.eval.DEFAULT_SIM`).
    tol
        Largest score change still counted as invariant.
    seed
        Random seed of the simulation and the permutation.
    keep_data
        Keep the datasets in the counterexample.

    Returns
    -------
    :class:`~metricscape.eval.CheckResult`.

    Examples
    --------
    >>> import metricscape as ms
    >>> ms.eval.is_anonymous(ms.eval.toy_batch_mixing, sim_params={"n_cells": 300}).passed
    True
    """
    adata = simulate(sim_params, seed)
    candidates = standard_candidates(adata)
    perm = np.random.default_rng(seed).permutation(adata.n_obs)
    shuffled = adata[perm].copy()
    before = score(adata, metric, candidates)
    after = score(shuffled, metric, {k: v[perm] for k, v in candidates.items()})
    return invariance_result(
        "anonymity",
        before,
        after,
        "strong",
        tol,
        "Reordering the cells",
        _keep(keep_data, original=adata, reordered=shuffled),
    )


def is_independent_of_label_clones(
    metric: Metric,
    kind: Kind = "bio",
    *,
    sim_params: SimParams = None,
    tol: float = 0.02,
    seed: int = 0,
    keep_data: bool = True,
) -> CheckResult:
    """Independence of clones (labels): randomly splitting a cell type into two sub-labels changes nothing (strong).

    Parameters are as in :func:`is_anonymous`.

    Examples
    --------
    >>> import metricscape as ms
    >>> ms.eval.is_independent_of_label_clones(ms.eval.toy_label_purity, sim_params={"n_cells": 300}).passed
    False
    """
    adata = simulate(sim_params, seed)
    split = sim.split_label_clones(adata, seed=seed)
    candidates = standard_candidates(adata)
    before, after = score(adata, metric, candidates), score(split, metric, candidates)
    label = split.uns["perturbation"]["split_label"]
    return invariance_result(
        "label_clones",
        before,
        after,
        "strong",
        tol,
        f"Randomly splitting '{label}' into two labels",
        _keep(keep_data, original=adata, split=split),
    )


def is_independent_of_batch_clones(
    metric: Metric,
    kind: Kind = "batch",
    *,
    sim_params: SimParams = None,
    version: str = "weak",
    tol: float = 0.02,
    seed: int = 0,
    keep_data: bool = True,
) -> CheckResult:
    """Independence of clones (batches): splitting a batch into technical replicates changes nothing.

    The recommended version is weak (the method ranking stays); both violations are reported.

    Parameters not listed below are as in :func:`is_anonymous`.

    Parameters
    ----------
    version
        ``"weak"`` or ``"strong"``.

    Examples
    --------
    >>> import metricscape as ms
    >>> res = ms.eval.is_independent_of_batch_clones(ms.eval.toy_batch_mixing, sim_params={"n_cells": 300})
    >>> res.version, res.violation_strong > 0.02
    ('weak', True)
    """
    adata = simulate(sim_params, seed)
    split = sim.split_batch(adata, seed=seed)
    candidates = standard_candidates(adata)
    before, after = score(adata, metric, candidates), score(split, metric, candidates)
    batch = split.uns["perturbation"]["split_batch"]
    return invariance_result(
        "batch_clones",
        before,
        after,
        version,
        tol,
        f"Randomly splitting '{batch}' into two replicates",
        _keep(keep_data, original=adata, split=split),
    )


# --- calibration ---------------------------------------------------------------------------------


def is_symmetric(
    metric: Metric,
    kind: Kind = "batch",
    *,
    sim_params: SimParams = None,
    imbalance: float | None = None,
    max_score: float = 1.0,
    tol: float = 0.05,
    seed: int = 0,
    keep_data: bool = True,
) -> CheckResult:
    """Symmetry → tie: if the labels a metric judges carry no signal, every method gets the same score (strong).

    Batch metrics: the batch labels are random (no batch effect, imbalanced batch sizes), so every embedding
    is perfectly integrated and must reach ``max_score``. Biology metrics: the cell-type labels (and the
    cell-cycle scores) are shuffled across cells, so no embedding conserves the labelled biology better than
    another and all must tie. The violation is the largest gap between candidates (and, for batch metrics,
    to ``max_score``).

    Parameters not listed below are as in :func:`is_anonymous`.

    Parameters
    ----------
    imbalance
        Batch metrics: Gini coefficient of the random batch sizes; default: ``batch_imbalance`` of
        ``sim_params``, else 0.5.
    max_score
        Batch metrics: best possible score of the metric.

    Examples
    --------
    >>> import metricscape as ms
    >>> ms.eval.is_symmetric(ms.eval.toy_batch_mixing, sim_params={"n_cells": 300}).passed
    False
    >>> ms.eval.is_symmetric(ms.eval.toy_label_purity, "bio", sim_params={"n_cells": 300}).passed
    True
    """
    if kind == "batch":
        if imbalance is None:
            imbalance = float((sim_params or {}).get("batch_imbalance", 0.5))
        adata = simulate(sim_params, seed, batch_effect=0.0, batch_imbalance=imbalance)
        imbalance = adata.uns["sim_params"]["batch_imbalance"]
        scores = score(adata, metric, standard_candidates(adata))
        gap = float(max(max_score - scores.min(), scores.max() - scores.min()))
        what = f"Batch labels carry no signal (batch effect 0, size imbalance {imbalance:.2f})"
        worst = str(scores.idxmin())
        detail = f"'{worst}' scores {scores[worst]:.3f} instead of {max_score:g}."
        name = "random batches"
    else:
        adata = simulate(sim_params, seed)
        cols = [c for c in ("cell_type", "lineage", "S_score", "G2M_score") if c in adata.obs]
        perm = np.random.default_rng(seed).permutation(adata.n_obs)
        for c in cols:
            values = adata.obs[c].to_numpy()[perm]
            adata.obs[c] = pd.Categorical(values) if isinstance(adata.obs[c].dtype, pd.CategoricalDtype) else values
        scores = score(adata, metric, standard_candidates(adata))
        gap = float(scores.max() - scores.min())
        what = f"Shuffled labels carry no signal ({', '.join(cols)} permuted across cells)"
        hi, lo = str(scores.idxmax()), str(scores.idxmin())
        detail = f"'{hi}' scores {scores[hi]:.3f} but '{lo}' {scores[lo]:.3f} instead of a tie."
        name = "random labels"
    passed = gap <= tol
    table = long(**{name: scores})
    counterexample = None
    if not passed:
        counterexample = {
            "text": f"{what}, yet {detail}",
            "scores": table,
            "datasets": dict(_keep(keep_data, random_labels=adata) or {}),
        }
    return CheckResult("symmetry", passed, gap, "strong", table, gap, np.nan, counterexample)


# --- robustness to dataset composition -----------------------------------------------------------


def is_homogeneous(
    metric: Metric,
    kind: Kind = "batch",
    *,
    sim_params: SimParams = None,
    factor: int = 2,
    version: str = "weak",
    tol: float = 0.02,
    seed: int = 0,
    keep_data: bool = True,
) -> CheckResult:
    """Homogeneity: copying every cell ``factor`` times (same proportions) changes nothing (recommended: weak).

    Parameters not listed below are as in :func:`is_anonymous`.

    Parameters
    ----------
    factor
        Number of copies of every cell.
    version
        ``"weak"`` or ``"strong"``.

    Examples
    --------
    >>> import metricscape as ms
    >>> ms.eval.is_homogeneous(ms.eval.toy_batch_mixing, sim_params={"n_cells": 300}).violation_strong > 0
    True
    """
    adata = simulate(sim_params, seed)
    big = sim.scale_cells(adata, factor)
    candidates = standard_candidates(adata)
    before = score(adata, metric, candidates)
    after = score(big, metric, {k: np.tile(v, (factor, 1)) for k, v in candidates.items()})
    return invariance_result(
        "homogeneity",
        before,
        after,
        version,
        tol,
        f"Copying every cell {factor} times",
        _keep(keep_data, original=adata, copied=big),
    )


def is_iia(
    metric: Metric,
    kind: Kind = "batch",
    *,
    sim_params: SimParams = None,
    tol: float = 0.02,
    seed: int = 0,
    keep_data: bool = True,
) -> CheckResult:
    """Independence of irrelevant alternatives: whether a cell type is batch-specific does not change the judgement.

    Compares the oracle with a wrong method that merges the last cell type into another one (``merged``),
    once when the last type is shared by all batches and once when it is present only in ``batch_0``. Merging
    must not gain more from the batch-specific type than from the shared one (weak). For batch metrics this
    means a batch-specific type may be kept apart; for biology metrics the batch composition is irrelevant to
    how well the biology is conserved.

    Parameters are as in :func:`is_anonymous`.

    Examples
    --------
    >>> import metricscape as ms
    >>> ms.eval.is_iia(ms.eval.toy_batch_mixing, sim_params={"n_cells": 400}).passed
    False
    """

    def candidates(adata):
        oracle = sim.integrate(adata)
        labels = adata.obs["cell_type"].astype(str).to_numpy()
        last, target = sorted(np.unique(labels))[-1], sorted(np.unique(labels))[0]
        merged = oracle.copy()
        idx = labels == last
        merged[idx] += oracle[labels == target].mean(0) - oracle[idx].mean(0)
        return {"oracle": oracle, "merged": merged}

    shared = simulate(sim_params, seed, composition=0.0)
    specific = simulate(sim_params, seed, composition=1.0)
    s0, s1 = score(shared, metric, candidates(shared)), score(specific, metric, candidates(specific))
    gain0, gain1 = s0["merged"] - s0["oracle"], s1["merged"] - s1["oracle"]
    violation = float(max(0.0, gain1 - gain0))
    v_strong = float(abs(s1["oracle"] - s0["oracle"]))
    passed = violation <= tol
    table = long(**{"shared type": s0, "batch-specific type": s1})
    counterexample = None
    if not passed:
        counterexample = {
            "text": (
                f"When the last cell type exists only in batch_0, wrongly merging it into another type raises the "
                f"score from {s1['oracle']:.3f} (oracle) to {s1['merged']:.3f}; when it is shared, merging changes "
                f"the score by {gain0:+.3f}."
            ),
            "scores": table,
            "datasets": dict(_keep(keep_data, shared=shared, batch_specific=specific) or {}),
        }
    return CheckResult("iia", passed, violation, "weak", table, v_strong, violation, counterexample)


def is_consistent(
    metric: Metric,
    kind: Kind = "batch",
    *,
    sim_params: SimParams = None,
    tol: float = 0.02,
    seed: int = 0,
    keep_data: bool = True,
) -> CheckResult:
    """Consistency: a method that beats another on every lineage also beats it on the full dataset (weak).

    Simulates two lineages (``structure="hierarchy"``) and, besides the standard surrogates, two methods that
    integrate one lineage well and the other poorly. Flags Simpson-type reversals.

    Parameters are as in :func:`is_anonymous`.

    Examples
    --------
    >>> import metricscape as ms
    >>> ms.eval.is_consistent(ms.eval.toy_batch_mixing, sim_params={"n_cells": 400}).criterion
    'consistency'
    """
    adata = simulate(sim_params, seed, structure="hierarchy", cell_type_proportions=(0.25, 0.25, 0.25, 0.25))
    lineage = adata.obs["lineage"].astype(str).to_numpy()
    candidates = standard_candidates(adata)
    shift = dense(adata.obsm["batch_shift"])
    for good in ("lineage_0", "lineage_1"):
        strength = np.where(lineage == good, 1.0, 0.3)[:, None]
        candidates[f"{good}_first"] = dense(adata.X) - strength * shift
    full = score(adata, metric, candidates)
    parts = {}
    for name, sub in sim.subset_by(adata, "lineage").items():
        idx = lineage == name
        parts[name] = score(sub, metric, {k: v[idx] for k, v in candidates.items()})
    worst, pair = 0.0, None
    for a in full.index:
        for b in full.index:
            if all(p[a] - p[b] > tol for p in parts.values()) and full[b] - full[a] > worst:
                worst, pair = float(full[b] - full[a]), (a, b)
    passed = worst <= tol
    table = long(full=full, **parts)
    counterexample = None
    if not passed:
        a, b = pair  # type: ignore[misc]
        wins = ", ".join(f"{k}: {p[a]:.3f} > {p[b]:.3f}" for k, p in parts.items())
        counterexample = {
            "text": f"'{a}' beats '{b}' on every lineage ({wins}) but loses on the full dataset ({full[a]:.3f} < {full[b]:.3f}).",
            "scores": table,
            "datasets": dict(_keep(keep_data, full=adata) or {}),
        }
    return CheckResult("consistency", passed, worst, "weak", table, np.nan, worst, counterexample)


# --- validity ------------------------------------------------------------------------------------


def is_monotonic(
    metric: Metric,
    kind: Kind = "batch",
    *,
    sim_params: SimParams = None,
    strengths: Sequence[float] = (0.0, 0.25, 0.5, 0.75, 1.0),
    imbalances: Sequence[float] = (0.0, 0.5),
    tol: float = 0.02,
    seed: int = 0,
    keep_data: bool = True,
) -> CheckResult:
    """Monotonicity: better integration never scores worse, at every level of batch imbalance (strong).

    Batch metrics: the batch effect is removed in steps (:func:`~metricscape.sim.integrate`). Biology metrics:
    the biology of the oracle is removed in steps (:func:`~metricscape.sim.attenuate_biology`). The violation
    is the largest score decrease along increasing quality.

    Parameters not listed below are as in :func:`is_anonymous`.

    Parameters
    ----------
    strengths
        Quality levels (fraction of batch effect removed, or of biology kept).
    imbalances
        Batch imbalance levels (Gini coefficients) at which the sweep is repeated.

    Examples
    --------
    >>> import metricscape as ms
    >>> ms.eval.is_monotonic(ms.eval.toy_batch_mixing, sim_params={"n_cells": 300}).passed
    True
    """
    tables, worst, where, datasets = {}, 0.0, None, {}
    for imb in imbalances:
        adata = simulate(sim_params, seed, batch_imbalance=imb)
        imb = adata.uns["sim_params"]["batch_imbalance"]
        if kind == "batch":
            candidates = {f"quality_{q:g}": sim.integrate(adata, q) for q in strengths}
        else:
            candidates = {f"quality_{q:g}": sim.attenuate_biology(adata, 1 - q) for q in strengths}
        s = score(adata, metric, candidates)
        tables[f"imbalance {imb:g}"] = s
        datasets[f"imbalance_{imb:g}"] = adata
        drops = -np.diff(s.to_numpy())
        if drops.max() > worst:
            i = int(drops.argmax())
            worst, where = float(drops.max()), (imb, s.index[i], s.index[i + 1], s.iloc[i], s.iloc[i + 1])
    passed = worst <= tol
    table = long(**tables)
    counterexample = None
    if not passed:
        imb, lo, hi, s_lo, s_hi = where  # type: ignore[misc]
        aspect = "batch removal" if kind == "batch" else "biology conservation"
        counterexample = {
            "text": f"At batch imbalance {imb:g}, improving {aspect} from {lo} to {hi} lowers the score from {s_lo:.3f} to {s_hi:.3f}.",
            "scores": table,
            "datasets": datasets if keep_data else {},
        }
    return CheckResult("monotonicity", passed, worst, "strong", table, worst, np.nan, counterexample)


def is_pareto(
    metric: Metric,
    kind: Kind = "batch",
    *,
    sim_params: SimParams = None,
    tol: float = 0.02,
    seed: int = 0,
    keep_data: bool = True,
) -> CheckResult:
    """Pareto / unanimity: the oracle, best in batch removal and biology, scores at least as high as any other method.

    Compares the oracle with the standard surrogates and the OpenProblems controls ``no_integration``,
    ``shuffle_integration`` and ``shuffle_integration_by_cell_type`` (weak).

    Parameters are as in :func:`is_anonymous`.

    Examples
    --------
    >>> import metricscape as ms
    >>> ms.eval.is_pareto(ms.eval.toy_batch_mixing, sim_params={"n_cells": 300}).criterion
    'pareto'
    """
    adata = simulate(sim_params, seed)
    controls = sim.control_methods()
    candidates: dict[str, Any] = standard_candidates(adata)
    for name in ("no_integration", "shuffle_integration", "shuffle_integration_by_cell_type"):
        candidates[name] = controls[name](adata)
    s = score(adata, metric, candidates)
    others = s.drop("oracle")
    violation = float(max(0.0, others.max() - s["oracle"]))
    passed = violation <= tol
    table = long(scores=s)
    counterexample = None
    if not passed:
        best = str(others.idxmax())
        counterexample = {
            "text": f"'{best}' scores {others[best]:.3f}, above the oracle ({s['oracle']:.3f}), although the oracle is at least as good in every respect.",
            "scores": table,
            "datasets": dict(_keep(keep_data, dataset=adata) or {}),
        }
    return CheckResult("pareto", passed, violation, "weak", table, np.nan, violation, counterexample)


def is_sensitive_to_global_structure(
    metric: Metric,
    kind: Kind = "bio",
    *,
    sim_params: SimParams = None,
    tol: float = 0.02,
    seed: int = 0,
    keep_data: bool = True,
) -> CheckResult:
    """Global structure (debated): moving whole cell types matters to biology metrics and not to batch metrics.

    Simulates lineages (``structure="hierarchy"``), so the arrangement of cell types carries information, and
    compares the oracle with :func:`~metricscape.sim.drift_islands`, which keeps every cluster and its batch
    mixing but moves clusters to random places. Biology metrics (weak): the oracle must win by more than
    ``tol``; the violation is how far it falls short. Batch metrics (strong): batch mixing is the same in both
    embeddings, so the scores must tie; the violation is the score difference.

    Parameters are as in :func:`is_anonymous`.

    Examples
    --------
    >>> import metricscape as ms
    >>> ms.eval.is_sensitive_to_global_structure(ms.eval.toy_label_purity, sim_params={"n_cells": 300}).passed
    False
    """
    adata = simulate(sim_params, seed, structure="hierarchy")
    s = score(adata, metric, {"oracle": sim.integrate(adata), "drift_islands": sim.drift_islands(adata, seed=seed)})
    margin = float(s["oracle"] - s["drift_islands"])
    if kind == "bio":
        violation, version = max(0.0, tol - margin), "weak"
        passed = margin > tol
        text = (
            "Moving every cell type to a random place (same clusters, same mixing) changes the score only from "
            f"{s['oracle']:.3f} to {s['drift_islands']:.3f}."
        )
    else:
        violation, version = abs(margin), "strong"
        passed = violation <= tol
        text = (
            "Moving every cell type to a random place keeps the batch mixing of every cluster, yet the batch score "
            f"changes from {s['oracle']:.3f} to {s['drift_islands']:.3f}."
        )
    table = long(scores=s)
    counterexample = None
    if not passed:
        counterexample = {"text": text, "scores": table, "datasets": dict(_keep(keep_data, dataset=adata) or {})}
    v_strong = abs(margin) if version == "strong" else np.nan
    v_weak = violation if version == "weak" else np.nan
    return CheckResult("global_structure", passed, violation, version, table, v_strong, v_weak, counterexample)


# --- geometric invariance ------------------------------------------------------------------------


def _embedding_invariance(criterion, metric, transform, what, version, sim_params, tol, seed, keep_data):
    adata = simulate(sim_params, seed)
    candidates = standard_candidates(adata)
    before = score(adata, metric, candidates)
    after = score(adata, metric, {k: transform(v) for k, v in candidates.items()})
    return invariance_result(criterion, before, after, version, tol, what, _keep(keep_data, dataset=adata))


def is_isometry_invariant(
    metric: Metric,
    kind: Kind = "batch",
    *,
    sim_params: SimParams = None,
    shift: float = 20.0,
    tol: float = 0.02,
    seed: int = 0,
    keep_data: bool = True,
) -> CheckResult:
    """Isometry invariance: rotating, reflecting or shifting the embedding changes nothing (strong).

    Parameters not listed below are as in :func:`is_anonymous`.

    Parameters
    ----------
    shift
        Length of the translation.

    Examples
    --------
    >>> import metricscape as ms
    >>> ms.eval.is_isometry_invariant(ms.eval.toy_batch_mixing, sim_params={"n_cells": 300}).passed
    True
    """
    return _embedding_invariance(
        "isometry",
        metric,
        lambda X: sim.transform_embedding(X, rotate=True, shift=shift, seed=seed),
        f"Rotating the embedding and shifting it by {shift:g}",
        "strong",
        sim_params,
        tol,
        seed,
        keep_data,
    )


def is_scale_invariant(
    metric: Metric,
    kind: Kind = "batch",
    *,
    sim_params: SimParams = None,
    factor: float = 10.0,
    tol: float = 0.02,
    seed: int = 0,
    keep_data: bool = True,
) -> CheckResult:
    """Scale invariance: multiplying all embedding coordinates by a constant changes nothing (strong).

    Parameters not listed below are as in :func:`is_anonymous`.

    Parameters
    ----------
    factor
        Scale factor.

    Examples
    --------
    >>> import metricscape as ms
    >>> ms.eval.is_scale_invariant(ms.eval.toy_batch_mixing, sim_params={"n_cells": 300}).passed
    True
    """
    return _embedding_invariance(
        "scale",
        metric,
        lambda X: sim.transform_embedding(X, rotate=False, scale=factor),
        f"Multiplying the embedding by {factor:g}",
        "strong",
        sim_params,
        tol,
        seed,
        keep_data,
    )


def is_dimension_robust(
    metric: Metric,
    kind: Kind = "batch",
    *,
    sim_params: SimParams = None,
    extra_dims: Sequence[int] = (40, 190),
    version: str = "weak",
    tol: float = 0.02,
    seed: int = 0,
    keep_data: bool = True,
) -> CheckResult:
    """Dimension robustness: adding latent dimensions without signal barely changes the result (recommended: weak).

    Appends Gaussian noise dimensions (at the simulation's noise level) to every embedding
    (:func:`~metricscape.sim.change_dimensions`), for each number in ``extra_dims`` (by default from 10 to 50 and
    200 dimensions), and reports the worst level. The methods compared fail in different ways
    (:func:`~metricscape.eval.diverse_candidates`), so that reversals of the ranking can show.

    Parameters not listed below are as in :func:`is_anonymous`.

    Parameters
    ----------
    extra_dims
        Numbers of added noise dimensions.
    version
        ``"weak"`` or ``"strong"``.

    Examples
    --------
    >>> import metricscape as ms
    >>> ms.eval.is_dimension_robust(ms.eval.toy_batch_mixing, sim_params={"n_cells": 300}).criterion
    'dimension'
    """
    noise = float({**{"noise": 1.0}, **(sim_params or {})}["noise"])
    adata = simulate(sim_params, seed)
    candidates = diverse_candidates(adata, seed)
    before = score(adata, metric, candidates)
    tables, worst, worst_strong = {"before": before}, None, 0.0
    for m in extra_dims:
        changed = {k: sim.change_dimensions(v, v.shape[1] + m, noise=noise, seed=seed) for k, v in candidates.items()}
        after = score(adata, metric, changed)
        tables[f"+{m} dims"] = after
        res = invariance_result(
            "dimension", before, after, version, tol, f"Adding {m} noise dimensions", _keep(keep_data, dataset=adata)
        )
        worst_strong = max(worst_strong, res.violation_strong)
        if worst is None or res.violation > worst.violation:
            worst = res
    assert worst is not None
    worst.scores = long(**tables)
    worst.violation_strong = worst_strong
    if version == "strong":
        worst.violation = worst_strong
        worst.passed = worst_strong <= tol
    return worst


def _dataset_invariance(criterion, metric, change, what, version, sim_params, tol, seed, keep_data, **sim_overrides):
    adata = simulate(sim_params, seed, **sim_overrides)
    changed = change(adata)
    before = score(adata, metric, standard_candidates(adata))
    after = score(changed, metric, standard_candidates(changed))
    return invariance_result(
        criterion, before, after, version, tol, what, _keep(keep_data, original=adata, changed=changed)
    )


def is_density_robust(
    metric: Metric,
    kind: Kind = "batch",
    *,
    sim_params: SimParams = None,
    factor: float = 2.0,
    version: str = "weak",
    tol: float = 0.02,
    seed: int = 0,
    keep_data: bool = True,
) -> CheckResult:
    """Density robustness: making a cell type more diffuse in the dataset does not change the result (weak).

    The largest cell type is spread by ``factor`` around its centre (:func:`~metricscape.sim.change_density`);
    batch offsets and proportions stay, and all surrogates are rebuilt on the changed dataset.

    Parameters not listed below are as in :func:`is_anonymous`.

    Parameters
    ----------
    factor
        Spread factor.
    version
        ``"weak"`` or ``"strong"``.

    Examples
    --------
    >>> import metricscape as ms
    >>> ms.eval.is_density_robust(ms.eval.toy_batch_mixing, sim_params={"n_cells": 300}).criterion
    'density'
    """
    return _dataset_invariance(
        "density",
        metric,
        lambda a: sim.change_density(a, factor=factor),
        f"Making the largest cell type {factor:g}x more diffuse",
        version,
        sim_params,
        tol,
        seed,
        keep_data,
    )


def is_hyperparameter_robust(
    metric_factory: Callable[[Any], Metric] | None,
    params: Sequence[Any] = (),
    kind: Kind = "batch",
    *,
    sim_params: SimParams = None,
    tol: float = 0.02,
    seed: int = 0,
    keep_data: bool = True,
) -> CheckResult:
    """Hyperparameter robustness: the metric's own settings barely change the method ranking (weak).

    The methods compared fail in different ways (:func:`~metricscape.eval.diverse_candidates`), so that
    reversals of the ranking can show; ``violation_strong`` is the largest score change between settings.
    A metric without parameters (``metric_factory=None`` or fewer than two ``params``) is perfectly robust.

    Parameters not listed below are as in :func:`is_anonymous`.

    Parameters
    ----------
    metric_factory
        ``f(param) -> metric``, e.g. ``lambda k: partial(my_ilisi, k=k)``.
    params
        Settings to compare (e.g. neighbourhood sizes).

    Examples
    --------
    >>> import metricscape as ms
    >>> ms.eval.is_hyperparameter_robust(None).passed
    True
    >>> factory = lambda k: lambda adata, rep: ms.eval.toy_batch_mixing(adata, rep, k=k)
    >>> ms.eval.is_hyperparameter_robust(factory, [5, 50], sim_params={"n_cells": 300}).criterion
    'hyperparameters'
    """
    empty = pd.DataFrame(columns=["scenario", "candidate", "score"])
    if metric_factory is None or len(params) < 2:
        return CheckResult("hyperparameters", True, 0.0, "weak", empty, 0.0, 0.0)
    adata = simulate(sim_params, seed)
    candidates = diverse_candidates(adata, seed)
    per = {f"param={p}": score(adata, metric_factory(p), candidates) for p in params}
    keys = list(per)
    worst_w, pair_w, worst_s = 0.0, None, 0.0
    for i, a in enumerate(keys):
        for b in keys[i + 1 :]:
            for x, y in ((a, b), (b, a)):
                v, pair = weak_violation(per[x], per[y], tol)
                if v > worst_w:
                    worst_w, pair_w = v, (x, y, pair)
            worst_s = max(worst_s, float((per[a] - per[b]).abs().max()))
    passed = worst_w <= tol
    table = long(**per)
    counterexample = None
    if not passed:
        x, y, (c1, c2) = pair_w  # type: ignore[misc]
        counterexample = {
            "text": f"With {x}, '{c1}' beats '{c2}' ({per[x][c1]:.3f} > {per[x][c2]:.3f}); with {y} it loses ({per[y][c1]:.3f} < {per[y][c2]:.3f}).",
            "scores": table,
            "datasets": dict(_keep(keep_data, dataset=adata) or {}),
        }
    return CheckResult("hyperparameters", passed, worst_w, "weak", table, worst_s, worst_w, counterexample)


# --- debated: weighting --------------------------------------------------------------------------


def is_batch_weighted(
    metric: Metric,
    kind: Kind = "batch",
    *,
    sim_params: SimParams = None,
    n_batches: int = 4,
    imbalance: float = 0.6,
    ratio: float = 0.5,
    seed: int = 0,
    keep_data: bool = True,
) -> CheckResult:
    """Batch weighting (debated, descriptive): does every batch count equally, regardless of its size?

    Batch metrics only. Leaves one batch at a time unintegrated (:func:`~metricscape.sim.integrate` with
    ``batches``) and compares the score drops. ``passed`` is ``True`` if leaving out the smallest batch costs at
    least ``ratio`` times as much as leaving out the largest (batch weighting); ``False`` means the metric
    weights cells. ``violation`` is ``1 - drop_smallest / drop_largest`` (clipped to [0, 1]), i.e. how far the
    metric is from batch weighting; the drops are in the score table.

    Parameters not listed below are as in :func:`is_anonymous`.

    Parameters
    ----------
    n_batches
        Number of batches.
    imbalance
        Gini coefficient of the batch sizes.
    ratio
        Threshold on ``drop_smallest / drop_largest``.

    Examples
    --------
    >>> import metricscape as ms
    >>> ms.eval.is_batch_weighted(ms.eval.toy_batch_mixing, sim_params={"n_cells": 600}).passed
    False
    """
    if kind != "batch":
        return not_applicable("batch_weighting", "descriptive")
    adata = simulate(sim_params, seed, n_batches=n_batches, batch_imbalance=imbalance)
    sizes = adata.obs["batch"].value_counts()
    batches = list(sizes.index.astype(str))
    candidates = {"oracle": sim.integrate(adata)}
    for b in batches:
        candidates[f"without_{b}"] = sim.integrate(adata, batches=[x for x in batches if x != b])
    s = score(adata, metric, candidates)
    drops = pd.Series({b: s["oracle"] - s[f"without_{b}"] for b in batches})
    largest, smallest = str(sizes.idxmax()), str(sizes.idxmin())
    denom = drops[largest]
    rel = float(drops[smallest] / denom) if denom > 1e-9 else np.nan
    passed = bool(rel >= ratio) if np.isfinite(rel) else False
    violation = float(np.clip(1 - rel, 0, 1)) if np.isfinite(rel) else 1.0
    table = long(scores=s)
    text = (
        f"Leaving the smallest batch ({smallest}, {sizes[smallest]} cells) unintegrated lowers the score by "
        f"{drops[smallest]:.3f}; leaving the largest ({largest}, {sizes[largest]} cells) unintegrated lowers it by "
        f"{drops[largest]:.3f}."
    )
    counterexample = {"text": text, "scores": table, "datasets": dict(_keep(keep_data, dataset=adata) or {})}
    return CheckResult("batch_weighting", passed, violation, "descriptive", table, np.nan, np.nan, counterexample)
