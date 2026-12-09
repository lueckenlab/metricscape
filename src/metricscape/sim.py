"""Real and simulated search spaces over which metrics are explored.

A *search space* is a table with one row per point (e.g. a dataset) and one column per
covariate (e.g. batch imbalance). A real space comes from dataset metadata; a simulated
space is sampled from parameter ranges. Metric behaviour over a simulated space is either

- generated directly from a response function (:func:`~metricscape.sim.simulate_scores`), or
- measured by simulating :class:`~anndata.AnnData` datasets with known ground truth
  (:func:`~metricscape.sim.simulate_dataset`), integrating them with method surrogates
  (:func:`~metricscape.sim.integrate`, :func:`~metricscape.sim.overcorrect`,
  :func:`~metricscape.sim.drift_islands`) and controls (:mod:`metricscape.controls`), and scoring
  them with user metrics (:func:`~metricscape.sim.evaluate_space`).

Perturbations of real AnnData datasets (:func:`~metricscape.sim.subsample_batches`,
:func:`~metricscape.sim.pseudo_batches`, :func:`~metricscape.sim.restrict_cell_types`,
:func:`~metricscape.sim.coarsen_labels`, :func:`~metricscape.sim.subset_by`) vary one dataset
property while holding the rest of the dataset fixed.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any, cast

import numpy as np
import pandas as pd
from anndata import AnnData
from scipy import sparse

from . import controls as _controls
from .pp import gini


class SearchSpace:
    """Named covariate ranges defining a simulated search space.

    Parameters
    ----------
    ranges
        Mapping covariate name -> ``(low, high)`` bounds.

    Examples
    --------
    >>> import metricscape as ms
    >>> space = ms.sim.SearchSpace({"imbalance": (0, 1), "n_batches": (2, 10)})
    >>> space.grid(3)
       imbalance  n_batches
    0        0.0        2.0
    1        0.0        6.0
    2        0.0       10.0
    3        0.5        2.0
    4        0.5        6.0
    5        0.5       10.0
    6        1.0        2.0
    7        1.0        6.0
    8        1.0       10.0
    >>> space.sample(4).round(3)
       imbalance  n_batches
    0      0.637      8.506
    1      0.270      9.302
    2      0.041      6.853
    3      0.017      7.836
    """

    def __init__(self, ranges: Mapping[str, tuple[float, float]]):
        self.ranges = dict(ranges)

    def __repr__(self) -> str:
        return f"SearchSpace(ranges={self.ranges!r})"

    def grid(self, n: int = 10) -> pd.DataFrame:
        """Return a regular grid with ``n`` values per covariate (``n ** d`` points)."""
        axes = [np.linspace(lo, hi, n) for lo, hi in self.ranges.values()]
        mesh = np.meshgrid(*axes, indexing="ij")
        return pd.DataFrame({k: m.ravel() for k, m in zip(self.ranges, mesh, strict=True)})

    def sample(self, n: int = 100, seed: int | None = 0) -> pd.DataFrame:
        """Draw ``n`` uniformly random points from the space."""
        rng = np.random.default_rng(seed)
        return pd.DataFrame({k: rng.uniform(lo, hi, n) for k, (lo, hi) in self.ranges.items()}).rename_axis(None)


def simulate_scores(
    space: pd.DataFrame,
    responses: Mapping[tuple[str, str], Callable[[pd.DataFrame], np.ndarray]],
    noise: float = 0.0,
    seed: int | None = 0,
) -> pd.DataFrame:
    """Simulate a long score table over a search space.

    Parameters
    ----------
    space
        Points of the search space, one per row (see :meth:`SearchSpace.grid`/``sample``).
        Each row becomes a pseudo dataset ``"sim_<i>"`` carrying its covariates.
    responses
        Mapping ``(method_id, metric_id)`` -> function taking the space and returning the
        expected metric value for each point.
    noise
        Standard deviation of Gaussian noise added to every score.
    seed
        Random seed.

    Returns
    -------
    Long score table (see :data:`~metricscape.io.SCORE_COLUMNS`) merged with the covariates.

    Examples
    --------
    >>> import numpy as np
    >>> import metricscape as ms
    >>> space = ms.sim.SearchSpace({"imbalance": (0, 1)}).grid(3)
    >>> ms.sim.simulate_scores(
    ...     space,
    ...     {
    ...         ("scvi", "ilisi"): lambda s: 0.8 - 0.5 * s["imbalance"],  # drifts with imbalance
    ...         ("scvi", "ari"): lambda s: np.full(len(s), 0.7),  # constant
    ...     },
    ... )
      dataset_id  imbalance method_id metric_id  metric_value
    0      sim_0        0.0      scvi     ilisi          0.80
    1      sim_1        0.5      scvi     ilisi          0.55
    2      sim_2        1.0      scvi     ilisi          0.30
    3      sim_0        0.0      scvi       ari          0.70
    4      sim_1        0.5      scvi       ari          0.70
    5      sim_2        1.0      scvi       ari          0.70
    """
    rng = np.random.default_rng(seed)
    base = space.reset_index(drop=True).copy()
    base.insert(0, "dataset_id", [f"sim_{i}" for i in range(len(base))])
    frames = []
    for (method, metric), fn in responses.items():
        values = np.asarray(fn(space), dtype=float) + rng.normal(0, noise, len(base))
        frames.append(base.assign(method_id=method, metric_id=metric, metric_value=values))
    return pd.concat(frames, ignore_index=True)


# --- data-level simulation -------------------------------------------------------------------


def batch_sizes(n_cells: int, n_batches: int, imbalance: float = 0.0) -> np.ndarray:
    """Batch sizes summing to ``n_cells`` whose Gini coefficient approximates ``imbalance``.

    Sizes follow a power law ``(i + 1) ** -a``; ``a`` is found by bisection. The largest
    reachable Gini for ``n`` batches is ``(n - 1) / n``, so larger targets are clipped.

    Parameters
    ----------
    n_cells
        Total number of cells.
    n_batches
        Number of batches.
    imbalance
        Target Gini coefficient of the batch sizes (0 = balanced).

    Returns
    -------
    Integer batch sizes (each at least 1), largest first.

    Examples
    --------
    >>> import metricscape as ms
    >>> ms.sim.batch_sizes(1000, 4, imbalance=0.0)
    array([250, 250, 250, 250])
    >>> sizes = ms.sim.batch_sizes(1000, 4, imbalance=0.5)
    >>> sizes
    array([684, 183,  84,  49])
    >>> round(ms.pp.gini(sizes), 2)
    0.5
    """
    n_batches = int(n_batches)
    ranks = np.arange(1, n_batches + 1, dtype=float)
    lo, hi = 0.0, 50.0
    for _ in range(60):
        a = (lo + hi) / 2
        if gini(ranks**-a) < imbalance:
            lo = a
        else:
            hi = a
    w = ranks**-lo
    sizes = np.maximum(1, np.floor(w / w.sum() * n_cells)).astype(int)
    sizes[0] += int(n_cells) - sizes.sum()
    return sizes


def simulate_dataset(
    n_cells: int = 2000,
    n_batches: int = 4,
    n_cell_types: int = 5,
    n_subtypes: int = 1,
    n_dims: int = 10,
    batch_imbalance: float = 0.0,
    batch_effect: float = 1.0,
    n_groups: int = 1,
    group_effect: float = 0.0,
    cell_type_overlap: float = 1.0,
    cell_type_imbalance: float = 0.0,
    composition_shift: float = 0.0,
    cell_type_sep: float = 5.0,
    subtype_sep: float = 1.0,
    noise: float = 1.0,
    seed: int | None = 0,
) -> AnnData:
    """Simulate a Gaussian-mixture dataset with controllable batch structure.

    Each cell is ``cell type mean + sub-type offset + group shift + batch shift + noise``.
    The parameters map onto the dataset properties discussed for scIB-type metrics:

    - ``batch_imbalance``: Gini coefficient of batch sizes (see :func:`~metricscape.sim.batch_sizes`);
    - ``n_groups`` / ``group_effect``: batches are nested in groups (e.g. sites) sharing a
      shift, giving *nested batch effects* when ``group_effect >> batch_effect``;
    - ``cell_type_overlap``: fraction of cell types present in each batch (``< 1`` creates
      batch-specific cell types / partial overlap);
    - ``cell_type_imbalance``: Gini coefficient of the overall cell-type proportions (rare cell types);
    - ``composition_shift``: how much cell-type proportions differ between batches (differential
      abundance): each batch is enriched for its own cell type (0 = same proportions, 1 = one cell
      type per batch), which raises the association between batch and cell type;
    - ``n_subtypes`` / ``subtype_sep``: within-cell-type structure, i.e. annotation
      granularity (``cell_type`` is coarse, ``cell_type_fine`` resolves sub-types).

    Integer parameters may be passed as floats (e.g. from :meth:`SearchSpace.sample`).

    Parameters
    ----------
    n_cells, n_batches, n_cell_types, n_subtypes, n_dims, n_groups
        Sizes; rounded to integers.
    batch_imbalance
        Target Gini coefficient of batch sizes.
    batch_effect, group_effect
        Standard deviation of per-batch and per-group shift vectors.
    cell_type_overlap
        Fraction of cell types present in each batch.
    cell_type_imbalance
        Target Gini coefficient of cell-type proportions.
    composition_shift
        Fraction of each batch drawn from its own enriched cell type (batch ``b`` enriches cell
        type ``b mod n_cell_types``).
    cell_type_sep, subtype_sep, noise
        Standard deviation of cell-type means, sub-type offsets and per-cell noise.
    seed
        Random seed.

    Returns
    -------
    Annotated data matrix with the observed (batch-affected) features in ``X``,
    ``batch``, ``batch_group``, ``cell_type`` and ``cell_type_fine`` in ``obs``, the perfectly
    integrated data in ``obsm["X_true"]``, the per-cell batch effect in ``obsm["batch_shift"]``
    and the parameters in ``uns["sim_params"]``.

    Examples
    --------
    >>> import pandas as pd
    >>> import metricscape as ms
    >>> adata = ms.sim.simulate_dataset(
    ...     n_cells=1000,
    ...     n_batches=4,
    ...     n_cell_types=4,
    ...     batch_imbalance=0.4,
    ...     n_groups=2,
    ...     group_effect=5,
    ...     cell_type_overlap=0.5,
    ... )
    >>> adata.shape
    (1000, 10)
    >>> list(adata.obsm)
    ['X_true', 'batch_shift']

    Imbalanced batches, each nested in one of two groups and holding half of the cell types:

    >>> pd.crosstab(adata.obs["batch"], adata.obs["cell_type"])
    cell_type  ct_0  ct_1  ct_2  ct_3
    batch
    batch_0     271   312     0     0
    batch_1       0   107   109     0
    batch_2       0     0    60    61
    batch_3      39     0     0    41
    >>> pd.crosstab(adata.obs["batch"], adata.obs["batch_group"])
    batch_group  group_0  group_1
    batch
    batch_0          583        0
    batch_1            0      216
    batch_2          121        0
    batch_3            0       80
    """
    params = {k: v for k, v in locals().items() if k != "seed"}
    rng = np.random.default_rng(seed)
    n_batches, n_cell_types, n_subtypes, n_dims = (int(round(x)) for x in (n_batches, n_cell_types, n_subtypes, n_dims))
    n_groups = max(1, min(int(round(n_groups)), n_batches))
    sizes = batch_sizes(int(n_cells), n_batches, batch_imbalance)

    ct_means = rng.normal(0, cell_type_sep, (n_cell_types, n_dims))
    sub_offsets = rng.normal(0, subtype_sep, (n_cell_types, n_subtypes, n_dims))
    group_shift = rng.normal(0, group_effect, (n_groups, n_dims))
    b_shift = rng.normal(0, batch_effect, (n_batches, n_dims))
    k = max(1, int(round(cell_type_overlap * n_cell_types)))
    weights = batch_sizes(10**6, n_cell_types, cell_type_imbalance) / 10**6

    parts: list[list[np.ndarray]] = [[], [], [], []]
    for b, size in enumerate(sizes):
        present = (b + np.arange(k)) % n_cell_types
        if cell_type_imbalance == 0 and composition_shift == 0:
            cell_types = rng.choice(present, size)
        else:
            p = weights[present] / weights[present].sum()
            p = (1 - composition_shift) * p + composition_shift * (present == b % n_cell_types)
            cell_types = rng.choice(present, size, p=p / p.sum())
        for part, values in zip(
            parts,
            (np.full(size, b), np.full(size, b % n_groups), cell_types, rng.integers(0, n_subtypes, size)),
            strict=True,
        ):
            part.append(values)
    batch, group, ct, sub = (np.concatenate(p) for p in parts)

    shift = group_shift[group] + b_shift[batch]
    X_true = ct_means[ct] + sub_offsets[ct, sub] + rng.normal(0, noise, (len(ct), n_dims))
    obs = pd.DataFrame(
        {
            "batch": pd.Categorical([f"batch_{b}" for b in batch]),
            "batch_group": pd.Categorical([f"group_{g}" for g in group]),
            "cell_type": pd.Categorical([f"ct_{c}" for c in ct]),
            "cell_type_fine": pd.Categorical([f"ct_{c}.{s}" for c, s in zip(ct, sub, strict=True)]),
        },
        index=[f"cell_{i}" for i in range(len(ct))],
    )
    return AnnData(
        X=(X_true + shift).astype(np.float32),
        obs=obs,
        var=pd.DataFrame(index=[f"dim_{i}" for i in range(n_dims)]),
        obsm={"X_true": X_true.astype(np.float32), "batch_shift": shift.astype(np.float32)},
        uns={"sim_params": params},
    )


#: Dataset features (see :func:`~metricscape.pp.dataset_features`) that set a
#: :func:`~metricscape.sim.simulate_dataset` parameter directly.
FEATURE_PARAMS: dict[str, str] = {
    "n_cells": "n_cells",
    "n_batches": "n_batches",
    "n_cell_types": "n_cell_types",
    "batch_imbalance_gini": "batch_imbalance",
    "cell_type_imbalance_gini": "cell_type_imbalance",
    "cell_type_overlap": "cell_type_overlap",
    "n_donors": "n_groups",
}

#: Dataset features reached by calibrating a :func:`~metricscape.sim.simulate_dataset` parameter
#: (feature -> parameter, search range), in calibration order. ``cell_type_overlap`` and
#: ``cell_type_imbalance_gini`` are set directly first, then calibrated against the measured values,
#: since small batches miss rare cell types by chance and composition shifts change cell-type sizes.
CALIBRATED_FEATURES: dict[str, tuple[str, tuple[float, float]]] = {
    "cell_type_overlap": ("cell_type_overlap", (0.0, 1.0)),
    "batch_cell_type_association": ("composition_shift", (0.0, 1.0)),
    "cell_type_imbalance_gini": ("cell_type_imbalance", (0.0, 0.99)),
    "batch_variance_explained": ("batch_effect", (0.0, 50.0)),
}

_EXPRESSION_FEATURES = {"sparsity", "batch_variance_explained", "cell_type_variance_explained"}


def _measure(adata: AnnData, feature: str) -> float:
    from .pp import dataset_features

    return float(dataset_features(adata.copy(), expression=feature in _EXPRESSION_FEATURES)[feature])


def simulate_like(
    target: Mapping[str, Any] | pd.Series | None = None,
    max_cells: int | None = 5000,
    calibrate: bool = True,
    n_steps: int = 12,
    n_rounds: int = 2,
    seed: int | None = 0,
    **features,
) -> AnnData:
    """Simulate a dataset that is forced to have given dataset characteristics.

    Characteristics are named as in :func:`~metricscape.pp.dataset_features`, so a row of
    :func:`~metricscape.pp.dataset_feature_table` computed on a real dataset produces a simulated
    counterpart with known ground truth. Size, imbalance and overlap features set simulation
    parameters directly (:data:`~metricscape.sim.FEATURE_PARAMS`); cell-type overlap, batch-cell-type
    association, cell-type imbalance and batch variance explained are then reached by bisection on
    the measured values (:data:`~metricscape.sim.CALIBRATED_FEATURES`), in rounds, as they interact. Check the result with
    :func:`~metricscape.sim.characteristic_fit`.

    Combined with :func:`~metricscape.sim.simulate_space`, this varies one characteristic while
    holding the others at a real dataset's values::

        simulate_space(space, simulate=functools.partial(simulate_like, real_features))

    Parameters
    ----------
    target
        Dataset characteristics, e.g. a row of :func:`~metricscape.pp.dataset_feature_table`.
        Unknown or missing (NaN) entries are ignored.
    max_cells
        Cap on ``n_cells`` to keep simulations of large atlases small (``None``: no cap). Fewer cells
        make small batches smaller, which can lower the reachable ``cell_type_overlap``.
    calibrate
        Calibrate :data:`~metricscape.sim.CALIBRATED_FEATURES` present in the target.
    n_steps
        Bisection steps per calibrated feature.
    n_rounds
        Calibration rounds over all calibrated features (coordinate-wise).
    seed
        Random seed, shared by all calibration runs.
    features
        Characteristics overriding ``target`` (e.g. ``batch_imbalance_gini=0.6``), or
        :func:`~metricscape.sim.simulate_dataset` parameters passed through unchanged (e.g. ``n_dims``).

    Returns
    -------
    Simulated dataset (see :func:`~metricscape.sim.simulate_dataset`) with the forced characteristics
    in ``uns["target_features"]``. Not every combination is reachable with the simulation model
    (e.g. overlap is discrete in the number of cell types per batch, and strong batch-cell-type
    association limits how balanced cell types can be); check the achieved values with
    :func:`~metricscape.sim.characteristic_fit`. A target ``n_donors`` (at most ``n_batches``) nests batches in
    donors, stored in ``obs["donor_id"]``.

    Examples
    --------
    >>> import metricscape as ms

    Characteristics as computed by :func:`~metricscape.pp.dataset_features`, e.g. of a real dataset:

    >>> target = {
    ...     "n_cells": 1500,
    ...     "n_batches": 6,
    ...     "n_cell_types": 5,
    ...     "batch_imbalance_gini": 0.5,
    ...     "cell_type_imbalance_gini": 0.3,
    ...     "batch_cell_type_association": 0.3,
    ...     "batch_variance_explained": 0.4,
    ... }
    >>> adata = ms.sim.simulate_like(target)
    >>> ms.sim.characteristic_fit(adata).round(2)
      dataset_id                      feature  target  achieved  error
    0    dataset                      n_cells  1500.0   1500.00   0.00
    1    dataset                    n_batches     6.0      6.00   0.00
    2    dataset                 n_cell_types     5.0      5.00   0.00
    3    dataset         batch_imbalance_gini     0.5      0.50   0.00
    4    dataset     cell_type_imbalance_gini     0.3      0.30   0.00
    5    dataset  batch_cell_type_association     0.3      0.29  -0.01
    6    dataset     batch_variance_explained     0.4      0.40  -0.00

    Vary one characteristic while forcing the others:

    >>> from functools import partial
    >>> space = ms.sim.SearchSpace({"batch_imbalance_gini": (0, 0.6)}).grid(3)
    >>> datasets = ms.sim.simulate_space(space, simulate=partial(ms.sim.simulate_like, target, calibrate=False))
    >>> fit = ms.sim.characteristic_fit(datasets)
    >>> fit[fit["feature"] == "batch_imbalance_gini"].round(2)
       dataset_id               feature  target  achieved  error
    3       sim_0  batch_imbalance_gini     0.0       0.0    0.0
    10      sim_1  batch_imbalance_gini     0.3       0.3    0.0
    17      sim_2  batch_imbalance_gini     0.6       0.6    0.0
    """
    import inspect

    sim_args = set(inspect.signature(simulate_dataset).parameters) - {"seed"}
    params = {k: v for k, v in features.items() if k in sim_args and k not in FEATURE_PARAMS}
    wanted = {**(dict(target) if target is not None else {}), **{k: v for k, v in features.items() if k not in params}}
    wanted = {
        k: v.item() if hasattr(v, "item") else v
        for k, v in wanted.items()
        if (k in FEATURE_PARAMS or k in CALIBRATED_FEATURES) and pd.notna(v)
    }
    if max_cells is not None and "n_cells" in wanted:
        wanted["n_cells"] = min(int(wanted["n_cells"]), max_cells)
    for feat, value in wanted.items():
        if feat in FEATURE_PARAMS:
            params[FEATURE_PARAMS[feat]] = value
    if params.get("n_groups", 1) > params.get("n_batches", 4):  # donors crossed with batches: not nested
        params.pop("n_groups")
        wanted.pop("n_donors")

    todo = [(f, *CALIBRATED_FEATURES[f]) for f in CALIBRATED_FEATURES if calibrate and f in wanted]
    for feat, param, (lo, hi) in todo * n_rounds:
        goal = float(wanted[feat])
        for _ in range(n_steps):
            mid = (lo + hi) / 2
            trial: dict[str, Any] = {**params, param: mid}
            if _measure(simulate_dataset(**trial, seed=seed), feat) < goal:
                lo = mid
            else:
                hi = mid
        params[param] = (lo + hi) / 2

    adata = simulate_dataset(**params, seed=seed)
    if "n_donors" in wanted:  # batches are nested in donors
        adata.obs["donor_id"] = adata.obs["batch_group"]
    adata.uns["target_features"] = wanted
    return adata


def characteristic_fit(datasets: AnnData | Mapping[str, AnnData]) -> pd.DataFrame:
    """Compare forced characteristics with those measured on the simulated data.

    Parameters
    ----------
    datasets
        Dataset(s) from :func:`~metricscape.sim.simulate_like` (with ``uns["target_features"]``).

    Returns
    -------
    Table with ``dataset_id``, ``feature``, ``target``, ``achieved`` and ``error``
    (``achieved - target``).

    Examples
    --------
    >>> import metricscape as ms
    >>> adata = ms.sim.simulate_like(n_cells=800, n_batches=4, cell_type_imbalance_gini=0.4)
    >>> ms.sim.characteristic_fit(adata).round(3)
      dataset_id                   feature  target  achieved  error
    0    dataset                   n_cells   800.0   800.000  0.000
    1    dataset                 n_batches     4.0     4.000  0.000
    2    dataset  cell_type_imbalance_gini     0.4     0.401  0.001
    """
    from .pp import dataset_features

    if isinstance(datasets, AnnData):
        datasets = {"dataset": datasets}
    rows = []
    for dataset_id, adata in datasets.items():
        target = adata.uns.get("target_features", {})
        expression = bool(_EXPRESSION_FEATURES & set(target))
        achieved = dataset_features(adata.copy(), expression=expression)
        rows += [
            {"dataset_id": dataset_id, "feature": f, "target": t, "achieved": achieved[f], "error": achieved[f] - t}
            for f, t in target.items()
        ]
    return pd.DataFrame(rows, columns=["dataset_id", "feature", "target", "achieved", "error"])


# --- method surrogates -----------------------------------------------------------------------


def _rep(adata: AnnData, use_rep: str | None) -> np.ndarray:
    """Dense copy of ``adata.X`` or ``adata.obsm[use_rep]``; surrogates shift every entry, so their output is dense."""
    X = adata.X if use_rep is None else adata.obsm[use_rep]
    if sparse.issparse(X):
        return cast(Any, X).toarray().astype(float)
    return np.array(X, dtype=float)


def integrate(
    adata: AnnData, strength: float = 1.0, nested_only: bool = False, group_key: str = "batch_group"
) -> np.ndarray:
    """Remove a fraction of the known batch effect (dose-response surrogate of a method).

    Parameters
    ----------
    adata
        Simulated dataset from :func:`~metricscape.sim.simulate_dataset` (uses ``obsm["batch_shift"]``).
    strength
        0 = unintegrated, 1 = oracle integration.
    nested_only
        Only remove the within-group batch component, leaving group (site) effects in place:
        a partially successful integration under nested batch effects.
    group_key
        Column in ``adata.obs`` with the group each batch is nested in.

    Returns
    -------
    Integrated cells x dims embedding.

    Examples
    --------
    >>> import numpy as np
    >>> import metricscape as ms
    >>> adata = ms.sim.simulate_dataset(n_cells=500, n_groups=2, group_effect=5)
    >>> bool(np.allclose(ms.sim.integrate(adata), adata.obsm["X_true"], atol=1e-5))
    True
    >>> bool(np.allclose(ms.sim.integrate(adata, strength=0), adata.X))
    True

    With ``nested_only``, the group (site) effect remains:

    >>> residual = ms.sim.integrate(adata, nested_only=True) - adata.obsm["X_true"]
    >>> group = adata.obs["batch_group"].to_numpy()
    >>> bool(np.allclose(residual[group == "group_0"].std(axis=0), 0, atol=1e-5))
    True
    >>> bool(np.allclose(residual[group == "group_0"].mean(0), residual[group == "group_1"].mean(0)))
    False
    """
    shift = np.asarray(adata.obsm["batch_shift"], dtype=float)
    if nested_only:
        groups = adata.obs[group_key].to_numpy()
        shift = shift.copy()
        for g in pd.unique(groups):
            idx = groups == g
            shift[idx] -= shift[idx].mean(axis=0)
    return _rep(adata, None) - strength * shift


def overcorrect(
    adata: AnnData, label_key: str = "cell_type", use_rep: str | None = "X_true", strength: float = 1.0
) -> np.ndarray:
    """Pull cells towards their label centroid, erasing within-label variation.

    ``strength=1`` collapses each label to a point, the limit of label-supervised methods
    (and of the positive control :func:`~metricscape.controls.embed_cell_types`); use coarse
    labels to also erase sub-types.

    Parameters
    ----------
    adata
        Annotated data matrix.
    label_key
        Label column in ``adata.obs``; cells are pulled to their label centroid.
    use_rep
        Embedding in ``adata.obsm`` to start from (``None`` uses ``adata.X``).
    strength
        0 = unchanged, 1 = collapsed to centroids.

    Returns
    -------
    Overcorrected cells x dims embedding.

    Examples
    --------
    >>> import numpy as np
    >>> import metricscape as ms
    >>> adata = ms.sim.simulate_dataset(n_cells=500, n_subtypes=3)
    >>> emb = ms.sim.overcorrect(adata, label_key="cell_type", strength=1)

    Every cell type collapses to a point, erasing its sub-types:

    >>> round(float(emb[adata.obs["cell_type"] == "ct_0"].std(axis=0).max()), 3)
    0.0
    """
    X = _rep(adata, use_rep)
    labels = adata.obs[label_key].to_numpy()
    out = X.copy()
    for lab in pd.unique(labels):
        idx = labels == lab
        out[idx] = X[idx] + strength * (X[idx].mean(axis=0) - X[idx])
    return out


def drift_islands(
    adata: AnnData,
    label_key: str = "cell_type",
    use_rep: str | None = "X_true",
    scale: float | None = None,
    seed: int | None = 0,
) -> np.ndarray:
    """Move each label's cells to a random location, keeping within-label structure.

    Mimics the *Islander* failure mode (Wang et al., 2025): clusters stay pure and
    batch-mixed, but relationships between cell types become arbitrary.

    Parameters
    ----------
    adata
        Annotated data matrix.
    label_key
        Label column in ``adata.obs``.
    use_rep
        Embedding in ``adata.obsm`` to start from (``None`` uses ``adata.X``).
    scale
        Standard deviation of the new centroids (default: that of the original centroids).
    seed
        Random seed.

    Returns
    -------
    Cells x dims embedding with relocated labels.

    Examples
    --------
    >>> import numpy as np
    >>> import metricscape as ms
    >>> adata = ms.sim.simulate_dataset(n_cells=500)
    >>> emb = ms.sim.drift_islands(adata, seed=1)

    Within-cell-type structure is kept, the arrangement of cell types is not:

    >>> idx = (adata.obs["cell_type"] == "ct_0").to_numpy()
    >>> X = adata.obsm["X_true"][idx]
    >>> bool(np.allclose(emb[idx] - emb[idx].mean(0), X - X.mean(0), atol=1e-5))
    True
    >>> bool(np.allclose(emb[idx].mean(0), X.mean(0)))
    False
    """
    rng = np.random.default_rng(seed)
    X = _rep(adata, use_rep)
    labels = adata.obs[label_key].to_numpy()
    uniq = pd.unique(labels)
    centroids = np.stack([X[labels == lab].mean(axis=0) for lab in uniq])
    scale = centroids.std() if scale is None else scale
    out = X.copy()
    for lab, c in zip(uniq, centroids, strict=True):
        idx = labels == lab
        out[idx] = X[idx] - c + rng.normal(0, scale, X.shape[1])
    return out


def control_methods(
    batch_key: str = "batch", label_key: str = "cell_type", layer: str | None = None, n_comps: int = 50
) -> dict[str, Callable[[AnnData], Any]]:
    """OpenProblems control methods as ``adata -> embedding`` callables for :func:`~metricscape.sim.evaluate_datasets`.

    Wraps :mod:`metricscape.controls`: the global PCA is cached in ``adata.obsm["X_pca"]`` and shared
    between controls, and ``embed_cell_types`` returns a sparse matrix.

    Parameters
    ----------
    batch_key, label_key
        Batch and cell-type columns of ``adata.obs``.
    layer
        Layer holding the features (default: ``adata.X``).
    n_comps
        PCA components (capped at ``min(adata.shape) - 1``).

    Returns
    -------
    Mapping control id -> ``f(adata) -> embedding`` (dense or sparse).

    Examples
    --------
    >>> import metricscape as ms
    >>> methods = ms.sim.control_methods()
    >>> sorted(methods)
    ['embed_cell_types', 'embed_cell_types_jittered', 'no_integration', 'no_integration_batch', 'shuffle_integration', 'shuffle_integration_by_batch', 'shuffle_integration_by_cell_type']
    >>> adata = ms.sim.simulate_dataset(n_cells=200)
    >>> methods["no_integration"](adata).shape
    (200, 9)
    """

    def make(name):
        def run(adata: AnnData):
            _controls.run_controls(
                adata, batch_key, label_key, layer=layer, controls=[name], n_comps=n_comps, key_prefix="_tmp_"
            )
            return adata.obsm.pop(f"_tmp_{name}")

        return run

    return {name: make(name) for name in _controls.CONTROL_TYPES}


def simulate_space(
    space: pd.DataFrame, simulate: Callable[..., AnnData] = simulate_dataset, seed: int | None = 0
) -> dict[str, AnnData]:
    """Simulate one dataset per search-space point.

    Parameters
    ----------
    space
        Search-space points; each column is passed to ``simulate`` as a keyword argument.
    simulate
        Dataset simulator taking the covariates and ``seed`` and returning an AnnData.
    seed
        Base seed; point ``i`` uses ``seed + i``.

    Returns
    -------
    Mapping ``"sim_<i>"`` -> simulated dataset. The point's covariates are stored in
    ``adata.uns["search_space"]``, from where :func:`~metricscape.sim.evaluate_datasets` reads them.

    Examples
    --------
    >>> import metricscape as ms
    >>> space = ms.sim.SearchSpace({"batch_imbalance": (0, 0.6)}).grid(3).assign(n_cells=500)
    >>> datasets = ms.sim.simulate_space(space)
    >>> {k: adata.shape for k, adata in datasets.items()}
    {'sim_0': (500, 10), 'sim_1': (500, 10), 'sim_2': (500, 10)}
    >>> datasets["sim_2"].uns["search_space"]
    {'batch_imbalance': 0.6, 'n_cells': 500.0}
    """
    out = {}
    for i, (_, row) in enumerate(space.reset_index(drop=True).iterrows()):
        point = {str(k): v for k, v in row.items()}
        adata = simulate(**point, seed=None if seed is None else seed + i)
        adata.uns["search_space"] = point
        out[f"sim_{i}"] = adata
    return out


def _covariates(adata: AnnData) -> dict[str, Any]:
    """Covariates recorded by the simulation and perturbation functions."""
    return {**adata.uns.get("search_space", {}), **adata.uns.get("perturbation", {})}


def evaluate_datasets(
    datasets: Mapping[str, AnnData],
    metrics: Mapping[str, Callable[[AnnData, str], float]],
    methods: Mapping[str, Callable[[AnnData], Any]] | None = None,
    features: bool = False,
    batch_key: str = "batch",
    label_key: str = "cell_type",
) -> pd.DataFrame:
    """Integrate datasets with each method and compute metrics.

    Works on any AnnData: simulated (:func:`~metricscape.sim.simulate_space`) or real and
    perturbed (e.g. :func:`~metricscape.sim.subsample_batches`). Each method's embedding is stored
    in ``adata.obsm["X_<method>"]`` (in place), and every metric is called as
    ``metric(adata, use_rep)`` with that key, following the ``use_rep`` convention of
    :func:`scanpy.pp.neighbors`.

    Parameters
    ----------
    datasets
        Mapping dataset id -> annotated data matrix.
    metrics
        Mapping metric id -> ``f(adata, use_rep) -> float`` (e.g. wrappers of ``scib-metrics``).
    methods
        Mapping method id -> ``f(adata) -> embedding`` (dense or sparse). Defaults to
        :func:`~metricscape.sim.control_methods` (where ``no_integration`` is the unintegrated
        baseline) and, for simulated datasets with a known batch effect, the oracle
        (:func:`~metricscape.sim.integrate`).
    features
        Also add :func:`~metricscape.pp.dataset_features` as covariates.
    batch_key, label_key
        Batch and cell-type columns in ``adata.obs`` used by the default controls and ``features``.

    Returns
    -------
    Long score table (see :data:`~metricscape.io.SCORE_COLUMNS`) with the covariates recorded in
    ``adata.uns["search_space"]`` and ``adata.uns["perturbation"]`` (and, optionally, dataset features).

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> import scanpy as sc
    >>> import metricscape as ms

    A toy batch-mixing metric on a :func:`scanpy.pp.neighbors` graph: the fraction of neighbours from another batch.

    >>> def batch_mixing(adata, use_rep):
    ...     sc.pp.neighbors(adata, use_rep=use_rep, n_neighbors=10, key_added=f"{use_rep}_knn")
    ...     knn = adata.obsp[f"{use_rep}_knn_distances"].copy()
    ...     knn.data[:] = 1  # neighbours at distance 0 are stored explicitly
    ...     onehot = pd.get_dummies(adata.obs["batch"]).to_numpy(float)
    ...     same = np.asarray((knn @ onehot * onehot).sum(1)) / np.asarray(knn.sum(1)).ravel()
    ...     return float(1 - same.mean())

    Perturb one dataset to three levels of batch imbalance and score the perturbed AnnData objects:

    >>> adata = ms.sim.simulate_dataset(n_cells=1000, batch_effect=3)
    >>> datasets = {f"imbalance_{x}": ms.sim.subsample_batches(adata, imbalance=x) for x in (0.0, 0.3, 0.6)}
    >>> scores = ms.sim.evaluate_datasets(
    ...     datasets,
    ...     metrics={"mixing": batch_mixing},
    ...     methods={"oracle": ms.sim.integrate, "unintegrated": lambda a: a.X},
    ... )
    >>> scores.round(2)[["dataset_id", "batch_imbalance", "method_id", "metric_value"]]
          dataset_id  batch_imbalance     method_id  metric_value
    0  imbalance_0.0              0.0        oracle          0.75
    1  imbalance_0.0              0.0  unintegrated          0.00
    2  imbalance_0.3              0.3        oracle          0.67
    3  imbalance_0.3              0.3  unintegrated          0.00
    4  imbalance_0.6              0.6        oracle          0.37
    5  imbalance_0.6              0.6  unintegrated          0.08

    Embeddings stay in the AnnData objects:

    >>> list(datasets["imbalance_0.3"].obsm)
    ['X_true', 'batch_shift', 'X_oracle', 'X_unintegrated']
    """
    from .pp import dataset_features

    rows = []
    for dataset_id, adata in datasets.items():
        covariates = _covariates(adata)
        if features:
            covariates |= dataset_features(adata, batch_key, label_key)
        todo = methods
        if todo is None:
            todo = dict(control_methods(batch_key, label_key))
            if "batch_shift" in adata.obsm:
                todo = {"oracle": integrate, **todo}
        for method, fn in todo.items():
            key = f"X_{method}"
            adata.obsm[key] = fn(adata)
            for metric, mfn in metrics.items():
                rows.append(
                    {
                        "dataset_id": dataset_id,
                        "method_id": method,
                        "metric_id": metric,
                        **covariates,
                        "metric_value": float(mfn(adata, key)),
                    }
                )
    return pd.DataFrame(rows)


def evaluate_space(
    space: pd.DataFrame,
    metrics: Mapping[str, Callable[[AnnData, str], float]],
    methods: Mapping[str, Callable[[AnnData], Any]] | None = None,
    simulate: Callable[..., AnnData] = simulate_dataset,
    seed: int | None = 0,
) -> pd.DataFrame:
    """Simulate a dataset per search-space point, integrate it and compute metrics.

    Shortcut for :func:`~metricscape.sim.simulate_space` followed by
    :func:`~metricscape.sim.evaluate_datasets`; use those two to keep the simulated AnnData objects
    (with all method embeddings in ``obsm``).

    Parameters
    ----------
    space
        Search-space points; each column is passed to ``simulate`` as a keyword argument.
    metrics
        Mapping metric id -> ``f(adata, use_rep) -> float`` (e.g. wrappers of ``scib-metrics``).
    methods
        Mapping method id -> ``f(adata) -> embedding`` (default: see
        :func:`~metricscape.sim.evaluate_datasets`).
    simulate
        Dataset simulator taking the covariates and ``seed`` and returning an AnnData.
    seed
        Base seed; point ``i`` uses ``seed + i``.

    Returns
    -------
    Long score table (see :data:`~metricscape.io.SCORE_COLUMNS`) merged with the covariates.

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> import scanpy as sc
    >>> import metricscape as ms

    A toy batch-mixing metric on a :func:`scanpy.pp.neighbors` graph: the fraction of neighbours from another batch.

    >>> def batch_mixing(adata, use_rep):
    ...     sc.pp.neighbors(adata, use_rep=use_rep, n_neighbors=10, key_added=f"{use_rep}_knn")
    ...     knn = adata.obsp[f"{use_rep}_knn_distances"].copy()
    ...     knn.data[:] = 1  # neighbours at distance 0 are stored explicitly
    ...     onehot = pd.get_dummies(adata.obs["batch"]).to_numpy(float)
    ...     same = np.asarray((knn @ onehot * onehot).sum(1)) / np.asarray(knn.sum(1)).ravel()
    ...     return float(1 - same.mean())
    >>> space = ms.sim.SearchSpace({"batch_effect": (0, 10)}).grid(3).assign(n_cells=300)
    >>> scores = ms.sim.evaluate_space(
    ...     space,
    ...     metrics={"mixing": batch_mixing},
    ...     methods={"oracle": ms.sim.integrate, "unintegrated": lambda a: a.X},
    ... )
    >>> scores.round(2)[["dataset_id", "batch_effect", "method_id", "metric_value"]]
      dataset_id  batch_effect     method_id  metric_value
    0      sim_0           0.0        oracle          0.75
    1      sim_0           0.0  unintegrated          0.75
    2      sim_1           5.0        oracle          0.74
    3      sim_1           5.0  unintegrated          0.01
    4      sim_2          10.0        oracle          0.73
    5      sim_2          10.0  unintegrated          0.00
    """
    return evaluate_datasets(simulate_space(space, simulate, seed), metrics, methods)


# --- perturbations of real datasets ----------------------------------------------------------


def _record(adata: AnnData, **params) -> None:
    """Record perturbation parameters in ``adata.uns["perturbation"]`` (accumulating over perturbations)."""
    adata.uns["perturbation"] = {**adata.uns.get("perturbation", {}), **params}


def _subsample_to_gini(adata: AnnData, key: str, imbalance: float, seed: int | None) -> AnnData:
    """Downsample groups of ``adata.obs[key]`` to a power-law size profile with the target Gini coefficient."""
    rng = np.random.default_rng(seed)
    values = adata.obs[key].to_numpy()
    counts = pd.Series(values).value_counts()
    profile = batch_sizes(10**6, len(counts), imbalance) / 10**6
    total = (counts.to_numpy() / profile).min()
    target = np.maximum(1, np.floor(profile * total)).astype(int)
    keep = [
        rng.choice(np.flatnonzero(values == v), n, replace=False) for v, n in zip(counts.index, target, strict=True)
    ]
    return adata[np.sort(np.concatenate(keep))].copy()


def subsample_batches(adata: AnnData, imbalance: float, batch_key: str = "batch", seed: int | None = 0) -> AnnData:
    """Downsample cells so batch sizes reach a target Gini coefficient.

    Batch sizes are set to the power-law profile of :func:`~metricscape.sim.batch_sizes`, scaled to
    the largest size reachable without upsampling; batches keep their size rank.

    Parameters
    ----------
    adata
        Annotated data matrix.
    imbalance
        Target Gini coefficient.
    batch_key
        Batch column in ``adata.obs``.
    seed
        Random seed.

    Returns
    -------
    Subsampled copy of ``adata`` (cells keep their original order), with the target recorded in
    ``uns["perturbation"]["batch_imbalance"]``.

    Examples
    --------
    >>> import metricscape as ms
    >>> adata = ms.sim.simulate_dataset(n_cells=1000, batch_imbalance=0.1)
    >>> round(ms.pp.gini(adata.obs["batch"].value_counts()), 2)
    0.1
    >>> sub = ms.sim.subsample_batches(adata, imbalance=0.5)
    >>> sub.n_obs
    475
    >>> round(ms.pp.gini(sub.obs["batch"].value_counts()), 2)
    0.5
    >>> sub.uns["perturbation"]
    {'batch_imbalance': 0.5}
    """
    out = _subsample_to_gini(adata, batch_key, imbalance, seed)
    _record(out, batch_imbalance=imbalance)
    return out


def subsample_cell_types(
    adata: AnnData, imbalance: float, label_key: str = "cell_type", seed: int | None = 0
) -> AnnData:
    """Downsample cells so cell-type sizes reach a target Gini coefficient (e.g. to create rare cell types).

    Cell-type counterpart of :func:`~metricscape.sim.subsample_batches`.

    Parameters
    ----------
    adata
        Annotated data matrix.
    imbalance
        Target Gini coefficient of cell-type sizes.
    label_key
        Cell-type column in ``adata.obs``.
    seed
        Random seed.

    Returns
    -------
    Subsampled copy of ``adata``, with the target recorded in
    ``uns["perturbation"]["cell_type_imbalance"]``.

    Examples
    --------
    >>> import metricscape as ms
    >>> adata = ms.sim.simulate_dataset(n_cells=1000)
    >>> sub = ms.sim.subsample_cell_types(adata, imbalance=0.6)
    >>> round(ms.pp.gini(sub.obs["cell_type"].value_counts()), 2)
    0.61
    >>> sub.uns["perturbation"]
    {'cell_type_imbalance': 0.6}
    """
    out = _subsample_to_gini(adata, label_key, imbalance, seed)
    _record(out, cell_type_imbalance=imbalance)
    return out


def pseudo_batches(
    adata: AnnData, n_batches: int = 2, imbalance: float = 0.0, key_added: str = "pseudo_batch", seed: int | None = 0
) -> None:
    """Assign random batch labels without any batch effect (null scenario).

    A well-calibrated metric should report perfect mixing and integration methods should
    leave the data unchanged (Antonsson & Melsted, 2025).

    Parameters
    ----------
    adata
        Annotated data matrix; modified in place (labels in ``obs``, parameters in
        ``uns["perturbation"]``).
    n_batches
        Number of pseudo batches.
    imbalance
        Target Gini coefficient of pseudo-batch sizes.
    key_added
        Column of ``adata.obs`` to store the labels in.
    seed
        Random seed.

    Examples
    --------
    >>> import metricscape as ms
    >>> adata = ms.sim.simulate_dataset(n_cells=1000)
    >>> ms.sim.pseudo_batches(adata, n_batches=3, imbalance=0.3)
    >>> adata.obs["pseudo_batch"].value_counts()
    pseudo_batch
    pseudo_0    601
    pseudo_1    250
    pseudo_2    149
    Name: count, dtype: int64
    >>> adata.uns["perturbation"]
    {'n_pseudo_batches': 3, 'pseudo_batch_imbalance': 0.3}
    """
    sizes = batch_sizes(adata.n_obs, n_batches, imbalance)
    labels = np.repeat([f"pseudo_{i}" for i in range(len(sizes))], sizes)
    adata.obs[key_added] = pd.Categorical(np.random.default_rng(seed).permutation(labels))
    _record(adata, n_pseudo_batches=n_batches, pseudo_batch_imbalance=imbalance)


def restrict_cell_types(
    adata: AnnData,
    cell_type_overlap: float,
    batch_key: str = "batch",
    label_key: str = "cell_type",
    seed: int | None = 0,
) -> AnnData:
    """Drop cell types from batches so each batch keeps a fraction of its cell types.

    Creates partial cell-type overlap between batches (the iLISI/kBET failure case) in a real
    dataset. Every cell type is kept in at least one batch.

    Parameters
    ----------
    adata
        Annotated data matrix.
    cell_type_overlap
        Fraction of its cell types each batch keeps.
    batch_key, label_key
        Batch and cell-type columns in ``adata.obs``.
    seed
        Random seed.

    Returns
    -------
    Subset copy of ``adata``, with the overlap recorded in ``uns["perturbation"]["cell_type_overlap"]``.

    Examples
    --------
    >>> import pandas as pd
    >>> import metricscape as ms
    >>> adata = ms.sim.simulate_dataset(n_cells=1000, n_batches=3, n_cell_types=4)
    >>> sub = ms.sim.restrict_cell_types(adata, cell_type_overlap=0.5)
    >>> pd.crosstab(sub.obs["batch"], sub.obs["cell_type"])
    cell_type  ct_0  ct_1  ct_2  ct_3
    batch
    batch_0       0    75    89     0
    batch_1      82    75     0     0
    batch_2      97     0     0    84
    >>> sub.uns["perturbation"]
    {'cell_type_overlap': 0.5}
    """
    rng = np.random.default_rng(seed)
    batch, labels = adata.obs[batch_key].to_numpy(), adata.obs[label_key].to_numpy()
    keep_pairs = set()
    for b in pd.unique(batch):
        types = pd.unique(labels[batch == b])
        k = max(1, int(round(cell_type_overlap * len(types))))
        keep_pairs |= {(b, t) for t in rng.choice(types, k, replace=False)}
    for t in pd.unique(labels):
        if not any(p[1] == t for p in keep_pairs):
            keep_pairs.add((rng.choice(pd.unique(batch[labels == t])), t))
    mask = np.array([(b, t) in keep_pairs for b, t in zip(batch, labels, strict=True)])
    out = adata[mask].copy()
    _record(out, cell_type_overlap=cell_type_overlap)
    return out


def coarsen_labels(
    adata: AnnData, mapping: Mapping[str, str], label_key: str = "cell_type", key_added: str | None = None
) -> None:
    """Map fine labels to coarser ones to vary annotation granularity.

    Parameters
    ----------
    adata
        Annotated data matrix; modified in place (labels in ``obs``, the number of coarse labels in
        ``uns["perturbation"]["n_coarse_labels"]``).
    mapping
        Mapping fine label -> coarse label; unmapped labels are kept.
    label_key
        Label column in ``adata.obs``.
    key_added
        Column to store the coarse labels in (default: ``f"{label_key}_coarse"``).

    Examples
    --------
    >>> import metricscape as ms
    >>> adata = ms.sim.simulate_dataset(n_cells=100, n_subtypes=2)
    >>> ms.sim.coarsen_labels(adata, {"ct_0.0": "ct_0", "ct_0.1": "ct_0"}, label_key="cell_type_fine")
    >>> sorted(adata.obs["cell_type_fine_coarse"].unique())
    ['ct_0', 'ct_1.0', 'ct_1.1', 'ct_2.0', 'ct_2.1', 'ct_3.0', 'ct_3.1', 'ct_4.0', 'ct_4.1']
    >>> adata.uns["perturbation"]
    {'n_coarse_labels': 9}
    """
    coarse = adata.obs[label_key].astype(str).map(lambda x: mapping.get(x, x))
    adata.obs[key_added or f"{label_key}_coarse"] = pd.Categorical(coarse)
    _record(adata, n_coarse_labels=coarse.nunique())


def subset_by(adata: AnnData, key: str, min_cells: int = 0) -> dict[str, AnnData]:
    """Split a dataset into sub-datasets by a biological covariate (e.g. lineage, tissue).

    Augments a benchmark with more, smaller datasets that span a wider range of dataset
    properties.

    Parameters
    ----------
    adata
        Annotated data matrix.
    key
        Column of ``adata.obs`` to split by.
    min_cells
        Minimum cells per subset.

    Returns
    -------
    Mapping category -> copy of its cells, for categories with at least ``min_cells`` cells; the
    category is recorded in ``uns["perturbation"][key]``.

    Examples
    --------
    >>> import metricscape as ms
    >>> adata = ms.sim.simulate_dataset(n_cells=600, n_groups=2)
    >>> {group: sub.n_obs for group, sub in ms.sim.subset_by(adata, "batch_group").items()}
    {'group_0': 300, 'group_1': 300}
    >>> ms.sim.subset_by(adata, "batch_group")["group_1"].uns["perturbation"]
    {'batch_group': 'group_1'}
    """
    values = adata.obs[key].to_numpy()
    out = {}
    for v in pd.unique(values):
        if (values == v).sum() >= min_cells:
            out[str(v)] = adata[values == v].copy()
            _record(out[str(v)], **{key: str(v)})
    return out
