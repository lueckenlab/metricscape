"""Real and simulated search spaces over which metrics are explored.

A *search space* is a table with one row per point (e.g. a dataset) and one column per
covariate (e.g. batch imbalance). A real space comes from dataset metadata; a simulated
space is sampled from parameter ranges. Metric behaviour over a simulated space is either

- generated directly from a response function (:func:`~metricscape.sim.simulate_scores`), or
- measured on simulated datasets with known ground truth (:func:`~metricscape.sim.simulate_dataset`),
  integrated by method surrogates of known quality (:func:`~metricscape.sim.integrate`,
  :func:`~metricscape.sim.attenuate_biology`, :func:`~metricscape.sim.knob_embedding`,
  :func:`~metricscape.sim.overcorrect`, :func:`~metricscape.sim.drift_islands`) and scored with user metrics
  (:func:`~metricscape.sim.evaluate_datasets`, :func:`~metricscape.sim.evaluate_space`).

Perturbations of real AnnData datasets (:func:`~metricscape.sim.subsample_batches`,
:func:`~metricscape.sim.pseudo_batches`, :func:`~metricscape.sim.restrict_cell_types`,
:func:`~metricscape.sim.coarsen_labels`, :func:`~metricscape.sim.subset_by`) vary one dataset
property while holding the rest of the dataset fixed. Further perturbations
(:func:`~metricscape.sim.scale_cells`, :func:`~metricscape.sim.split_batch`,
:func:`~metricscape.sim.split_label_clones`, :func:`~metricscape.sim.change_density`,
:func:`~metricscape.sim.change_shape`) and embedding transformations
(:func:`~metricscape.sim.transform_embedding`, :func:`~metricscape.sim.change_dimensions`) feed the axiom
checks in :mod:`metricscape.eval`.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

import numpy as np
import pandas as pd
from anndata import AnnData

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


# --- simulated datasets with known ground truth -----------------------------------------------

#: Distance between any two cell-type centres (in units of ``noise``).
CELL_TYPE_DISTANCE = 8.0

#: Distance between any two batch centres at ``batch_effect = 1`` (in units of ``noise``).
BATCH_DISTANCE = 8.0
# Both are large enough that at these settings almost no nearest neighbours come from another type or batch.


def _ranks(values: np.ndarray) -> np.ndarray:
    """Rank of each value (0 = smallest)."""
    ranks = np.empty(len(values), dtype=int)
    ranks[np.argsort(values)] = np.arange(len(values))
    return ranks


def _simplex(n: int, distance: float, n_dims: int, rng: np.random.Generator) -> np.ndarray:
    """``n`` points that are all exactly ``distance`` apart, centred on 0 and randomly rotated.

    Two points lie at ``± distance / 2`` along a random direction. Needs ``n - 1 <= n_dims``.
    """
    if n - 1 > n_dims:
        raise ValueError(f"{n} equidistant centres need at least {n - 1} dimensions, got n_dims={n_dims}.")
    # drawn even when n < 2, so the random stream is consumed the same way every time
    random_directions = rng.normal(size=(n_dims, max(n - 1, 1)))
    if n < 2:
        return np.zeros((n, n_dims))
    # the corners of a regular simplex (pairwise distance sqrt(2)), written in n - 1 coordinates
    corners = np.eye(n) - 1 / n
    corners = corners @ np.linalg.svd(corners)[2][: n - 1].T
    # rotate them into a random (n - 1)-dimensional subspace and scale
    rotation = np.linalg.qr(random_directions)[0]
    return corners @ rotation.T * distance / np.sqrt(2)


def _exact_counts(proportions: np.ndarray, n: int) -> np.ndarray:
    """Split ``n`` into integer counts matching ``proportions`` (largest-remainder rounding)."""
    counts = np.floor(proportions * n).astype(int)
    remainders = proportions * n - counts
    counts[np.argsort(-remainders)[: n - counts.sum()]] += 1
    return counts


def _type_assignment(n_cells: int, cell_type_proportions, rng: np.random.Generator) -> tuple[np.ndarray, int]:
    """Cell-type index per cell, with exactly the requested proportions (in random order)."""
    proportions = np.asarray(cell_type_proportions, dtype=float)
    if proportions.ndim != 1 or (proportions < 0).any() or not np.isclose(proportions.sum(), 1):
        raise ValueError(f"`cell_type_proportions` must be non-negative and sum to 1, got {cell_type_proportions}.")
    n_types = len(proportions)
    return rng.permutation(np.repeat(np.arange(n_types), _exact_counts(proportions, n_cells))), n_types


def _cell_type_structure(
    n_cells: int,
    n_dims: int,
    rng: np.random.Generator,
    cell_type_proportions: tuple[float, ...] | list[float] = (0.3, 0.3, 0.3, 0.1),
    **_: Any,
) -> tuple[np.ndarray, dict[str, np.ndarray], np.ndarray]:
    """Discrete cell types: every cell sits on its type's centre.

    Cell types get exactly the requested proportions, and every pair of type centres is
    :data:`CELL_TYPE_DISTANCE` apart. Returns the coordinates, ``{"cell_type": labels}`` and the
    cell-type index per cell (the groups for :func:`assign_batches`).
    """
    types, n_types = _type_assignment(n_cells, cell_type_proportions, rng)
    centres = _simplex(n_types, CELL_TYPE_DISTANCE, n_dims, rng)
    labels = np.array([f"ct_{t}" for t in range(n_types)])[types]
    return centres[types], {"cell_type": labels}, types


def _hierarchy_structure(
    n_cells: int,
    n_dims: int,
    rng: np.random.Generator,
    cell_type_proportions: tuple[float, ...] | list[float] = (0.3, 0.3, 0.3, 0.1),
    n_lineages: int = 2,
    **_: Any,
) -> tuple[np.ndarray, dict[str, np.ndarray], np.ndarray]:
    """Cell types grouped into lineages: types of one lineage are closer to each other than to other lineages.

    Lineage centres are ``2 * CELL_TYPE_DISTANCE`` apart and the types of a lineage
    ``CELL_TYPE_DISTANCE / 2`` apart around their lineage centre, so the arrangement of cell types
    (global structure) carries information. Type ``t`` belongs to lineage ``t % n_lineages``.
    """
    types, n_types = _type_assignment(n_cells, cell_type_proportions, rng)
    lineage_of_type = np.arange(n_types) % n_lineages
    lineage_centres = _simplex(n_lineages, 2 * CELL_TYPE_DISTANCE, n_dims, rng)
    centres = np.zeros((n_types, n_dims))
    for lineage in range(n_lineages):
        members = np.flatnonzero(lineage_of_type == lineage)
        centres[members] = lineage_centres[lineage] + _simplex(len(members), CELL_TYPE_DISTANCE / 2, n_dims, rng)
    labels = np.array([f"ct_{t}" for t in range(n_types)])[types]
    lineages = np.array([f"lineage_{lineage}" for lineage in lineage_of_type])[types]
    return centres[types], {"cell_type": labels, "lineage": lineages}, types


def _trajectory_structure(
    n_cells: int,
    n_dims: int,
    rng: np.random.Generator,
    cell_type_proportions: tuple[float, ...] | list[float] = (0.3, 0.3, 0.3, 0.1),
    **_: Any,
) -> tuple[np.ndarray, dict[str, np.ndarray], np.ndarray]:
    """A continuous trajectory: cells lie along a curved path, and cell types are consecutive segments of it.

    The path is a random walk of ``n_types`` steps of length :data:`CELL_TYPE_DISTANCE` (turning by
    at most 90 degrees), so neighbouring types touch and their order along the path is the global
    structure. Also returns the position along the path (``pseudotime`` in ``[0, 1]``).
    """
    types, n_types = _type_assignment(n_cells, cell_type_proportions, rng)
    proportions = np.bincount(types, minlength=n_types) / n_cells
    bounds = np.concatenate([[0], np.cumsum(proportions)])
    within = rng.random(n_cells)
    pseudotime = bounds[types] + within * proportions[types]
    anchors = np.zeros((n_types + 1, n_dims))
    step = rng.normal(size=n_dims)
    for i in range(1, n_types + 1):
        new = rng.normal(size=n_dims)
        new -= min(0.0, float(new @ step / (step @ step))) * step  # never turn back
        step = new / np.linalg.norm(new) * CELL_TYPE_DISTANCE
        anchors[i] = anchors[i - 1] + step
    position = pseudotime * n_types
    segment = np.minimum(position.astype(int), n_types - 1)
    frac = (position - segment)[:, None]
    coords = anchors[segment] * (1 - frac) + anchors[segment + 1] * frac
    labels = np.array([f"ct_{t}" for t in range(n_types)])[types]
    return coords - anchors.mean(0), {"cell_type": labels, "pseudotime": pseudotime}, types


#: Biological structures for :func:`simulate_dataset`. Each generator takes ``(n_cells, n_dims, rng, **settings)``
#: and returns ``(coordinates, {obs column: values}, groups)``.
STRUCTURES: dict[str, Callable[..., tuple[np.ndarray, dict[str, np.ndarray], np.ndarray]]] = {
    "cell_type": _cell_type_structure,
    "hierarchy": _hierarchy_structure,
    "trajectory": _trajectory_structure,
}


def assign_batches(
    groups: np.ndarray, n_batches: int, composition: float, rng: np.random.Generator, imbalance: float = 0.0
) -> np.ndarray:
    """Assign cells to batches, optionally moving the **last group** into batch 0.

    Every group is split across batches, evenly or (with ``imbalance``) with the batch sizes of
    :func:`batch_sizes`. ``composition`` (0-1) then moves cells of the last group (the highest group index)
    into batch 0, so that a share ``1 / n_batches + composition * (1 - 1 / n_batches)`` of them is there: at 0
    they are evenly split, at 1 they are all in batch 0. The random numbers are drawn before ``composition``
    is used, so raising it only moves more of these cells and leaves all others in place.

    Parameters
    ----------
    groups
        Integer group per cell (from a structure generator).
    n_batches
        Number of batches.
    composition
        How batch-specific the last group is, in ``[0, 1]``.
    rng
        Random generator.
    imbalance
        Target Gini coefficient of the batch sizes within every group (0 = even split).

    Returns
    -------
    Batch index per cell.

    Examples
    --------
    >>> import numpy as np
    >>> import metricscape as ms
    >>> groups = np.repeat([0, 1], [6, 4])
    >>> ms.sim.assign_batches(groups, 2, composition=1.0, rng=np.random.default_rng(0))[groups == 1]
    array([0, 0, 0, 0])
    >>> batches = ms.sim.assign_batches(np.zeros(1000, int), 3, 0.0, np.random.default_rng(0), imbalance=0.5)
    >>> np.bincount(batches)
    array([803, 144,  53])
    """
    if not 0 <= composition <= 1:
        raise ValueError(f"`composition` must be in [0, 1], got {composition}.")
    groups = np.asarray(groups)
    n_batches = int(n_batches)
    order = rng.random(len(groups))  # random order within each group, for the even split
    move_order = rng.random(len(groups))  # which last-group cells move to batch 0 first
    batch = np.zeros(len(groups), dtype=int)
    if n_batches == 1:
        return batch

    shares = np.cumsum(batch_sizes(10**6, n_batches, imbalance) / 10**6)
    for g in np.unique(groups):
        cells = np.flatnonzero(groups == g)
        if imbalance > 0:
            quantile = (_ranks(order[cells]) + 0.5) / len(cells)
            batch[cells] = np.minimum(np.searchsorted(shares, quantile), n_batches - 1)
        else:
            batch[cells] = _ranks(order[cells]) % n_batches

    if composition > 0 or imbalance == 0:  # with imbalance, an even re-split of the last group would undo it
        last = np.flatnonzero(groups == groups.max())
        n_in_batch_0 = round((1 / n_batches + composition * (1 - 1 / n_batches)) * len(last))
        in_batch_0 = _ranks(move_order[last]) < n_in_batch_0
        other_batches = 1 + _ranks(order[last]) % (n_batches - 1)  # even split over batches 1, 2, ...
        batch[last] = np.where(in_batch_0, 0, other_batches)
    return batch


def simulate_dataset(
    structure: str = "cell_type",
    n_cells: int = 1000,
    n_batches: int = 2,
    n_dims: int = 10,
    noise: float = 1.0,
    batch_effect: float = 1.0,
    batch_imbalance: float = 0.0,
    composition: float = 0.0,
    cell_cycle: float = 0.0,
    seed: int | None = 0,
    cell_type_proportions: tuple[float, ...] | list[float] = (0.3, 0.3, 0.3, 0.1),
) -> AnnData:
    """Simulate an unintegrated dataset with known ground truth.

    ``X = biology + cell cycle + batch offset + noise``

    The dataset is the input to integration methods: ``X`` holds the uncorrected data, the perfectly
    integrated data (``biology + cell cycle + noise``) are stored in ``obsm["X_true"]`` and the per-cell batch
    offset in ``obsm["batch_shift"]``. Method surrogates with known quality turn the dataset into embeddings:
    :func:`integrate` (removes a fraction of the batch effect), :func:`attenuate_biology` (removes a fraction of
    the biology), :func:`knob_embedding` (both at once), :func:`overcorrect` and :func:`drift_islands`.
    All randomness comes from ``seed`` and is drawn before the settings are applied, so the same seed gives the
    same cells for any ``batch_effect``, ``composition`` or ``cell_cycle``.

    Parameters
    ----------
    structure
        Biological structure, a key of ``metricscape.sim.STRUCTURES``: ``"cell_type"`` (equidistant types),
        ``"hierarchy"`` (types grouped into lineages, ``obs["lineage"]``) or ``"trajectory"`` (types as segments
        of a curved path, ``obs["pseudotime"]``).
    n_cells, n_batches, n_dims
        Sizes.
    noise
        Standard deviation of the per-cell noise.
    batch_effect
        Distance between batch centres, in units of ``metricscape.sim.BATCH_DISTANCE`` = 8 (0 = no batch effect).
    batch_imbalance
        Target Gini coefficient of the batch sizes (see :func:`batch_sizes`; 0 = equal sizes).
    composition
        How batch-specific the last cell type is, in ``[0, 1]``: 0 = shared by all batches,
        1 = only in batch 0 (see :func:`assign_batches`).
    cell_cycle
        Radius of a cell-cycle circle added to the biology (0 = none). Each cell gets a random phase; its
        ``S_score`` and ``G2M_score`` (cosine and sine of the phase) are stored in ``obs``.
    seed
        Random seed.
    cell_type_proportions
        Proportion of each cell type; its length is the number of types.

    Returns
    -------
    AnnData with the uncorrected data in ``X``, the perfectly integrated data in ``obsm["X_true"]``, the batch
    offsets in ``obsm["batch_shift"]``, the noise-free biology in ``obsm["X_bio"]``, ``batch`` and the
    structure's annotation (e.g. ``cell_type``) in ``obs`` and the inputs in ``uns["sim_params"]``.

    Examples
    --------
    >>> import numpy as np
    >>> import metricscape as ms
    >>> adata = ms.sim.simulate_dataset(n_cells=1000, seed=0)
    >>> adata.shape
    (1000, 10)
    >>> adata.obs["cell_type"].value_counts().sort_index().tolist()
    [300, 300, 300, 100]
    >>> sorted(adata.obsm)
    ['X_bio', 'X_true', 'batch_shift']

    The data are the perfectly integrated data plus the batch offsets:

    >>> bool(np.allclose(adata.X, adata.obsm["X_true"] + adata.obsm["batch_shift"], atol=1e-5))
    True

    The same seed with other settings gives the same cells:

    >>> other = ms.sim.simulate_dataset(n_cells=1000, batch_effect=0.0, seed=0)
    >>> (other.obs == adata.obs).all().all()
    np.True_

    Batch imbalance and a batch-specific last cell type:

    >>> adata = ms.sim.simulate_dataset(n_cells=1000, n_batches=3, batch_imbalance=0.5, composition=1.0)
    >>> adata.obs["batch"].value_counts().sort_index().tolist()
    [823, 129, 48]
    >>> adata.obs.loc[adata.obs["cell_type"] == "ct_3", "batch"].unique().tolist()
    ['batch_0']
    """
    params = dict(locals())
    if structure not in STRUCTURES:
        raise ValueError(f"Unknown structure {structure!r}; available: {sorted(STRUCTURES)}.")
    n_cells, n_batches, n_dims = int(n_cells), int(n_batches), int(n_dims)

    # draw everything random first, each part from its own stream of the seed
    bio_rng, batch_rng, offset_rng, noise_rng, cycle_rng = (
        np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(5)
    )
    biology, annotation, groups = STRUCTURES[structure](
        n_cells, n_dims, bio_rng, cell_type_proportions=cell_type_proportions
    )
    batch = assign_batches(groups, n_batches, composition, batch_rng, imbalance=batch_imbalance)
    batch_offsets = _simplex(n_batches, BATCH_DISTANCE, n_dims, offset_rng)
    cell_noise = noise_rng.normal(size=(n_cells, n_dims)) * noise
    phase = cycle_rng.uniform(0, 2 * np.pi, n_cells)
    cycle_plane = np.linalg.qr(cycle_rng.normal(size=(n_dims, 2)))[0].T

    # then apply the settings
    s_score, g2m_score = np.cos(phase), np.sin(phase)
    x_bio = biology + cell_cycle * (s_score[:, None] * cycle_plane[0] + g2m_score[:, None] * cycle_plane[1])
    shift = batch_effect * batch_offsets[batch]
    x_true = x_bio + cell_noise

    obs = pd.DataFrame(
        {"batch": pd.Categorical([f"batch_{b}" for b in batch])}, index=[f"cell_{i}" for i in range(n_cells)]
    )
    for column, values in annotation.items():
        obs[column] = pd.Categorical(values) if values.dtype.kind in "OUS" else values
    if cell_cycle > 0:
        obs["S_score"], obs["G2M_score"] = s_score, g2m_score
    return AnnData(
        X=(x_true + shift).astype(np.float32),
        obs=obs,
        var=pd.DataFrame(index=[f"dim_{i}" for i in range(n_dims)]),
        obsm={
            "X_true": x_true.astype(np.float32),
            "batch_shift": shift.astype(np.float32),
            "X_bio": x_bio.astype(np.float32),
        },
        uns={"sim_params": params},
    )


# --- method surrogates with known quality ---------------------------------------------------------


def _rep(adata: AnnData, use_rep: str | None) -> np.ndarray:
    """Dense copy of ``adata.X`` or ``adata.obsm[use_rep]``; surrogates shift every entry, so their output is dense."""
    X: Any = adata.X if use_rep is None else adata.obsm[use_rep]
    X = X.toarray() if hasattr(X, "toarray") else np.asarray(X)
    return np.asarray(X, dtype=float)


def integrate(
    adata: AnnData,
    strength: float = 1.0,
    batches: list[str] | None = None,
    batch_key: str = "batch",
    nested_only: bool = False,
    group_key: str = "batch_group",
) -> np.ndarray:
    """Remove a known fraction of the batch effect (the oracle at ``strength=1``).

    Parameters
    ----------
    adata
        Simulated dataset from :func:`~metricscape.sim.simulate_dataset` (uses ``obsm["batch_shift"]``).
    strength
        Fraction of the batch effect removed (0 = unintegrated, 1 = perfectly integrated).
    batches
        Only integrate cells of these batches; the others keep their batch offset (e.g. leave a small
        batch unintegrated). Default: all batches.
    batch_key
        Batch column in ``adata.obs``.
    nested_only
        Only remove the within-group batch component, leaving group (site) effects in place:
        a partially successful integration under nested batch effects.
    group_key
        Column in ``adata.obs`` with the group each batch is nested in (for ``nested_only``).

    Returns
    -------
    Integrated cells x dims embedding.

    Examples
    --------
    >>> import numpy as np
    >>> import metricscape as ms
    >>> adata = ms.sim.simulate_dataset(n_cells=500, n_batches=3)
    >>> bool(np.allclose(ms.sim.integrate(adata), adata.obsm["X_true"], atol=1e-5))
    True

    Leave ``batch_2`` unintegrated:

    >>> emb = ms.sim.integrate(adata, batches=["batch_0", "batch_1"])
    >>> left = (adata.obs["batch"] == "batch_2").to_numpy()
    >>> (
    ...     bool(np.allclose(emb[left], adata.X[left], atol=1e-5)),
    ...     bool(np.allclose(emb[~left], adata.obsm["X_true"][~left], atol=1e-5)),
    ... )
    (True, True)
    """
    shift = np.asarray(adata.obsm["batch_shift"], dtype=float).copy()
    if nested_only:
        groups = adata.obs[group_key].to_numpy()
        for g in pd.unique(groups):
            idx = groups == g
            shift[idx] -= shift[idx].mean(axis=0)
    if batches is not None:
        shift[~adata.obs[batch_key].isin(batches).to_numpy()] = 0
    return _rep(adata, None) - strength * shift


def attenuate_biology(adata: AnnData, strength: float = 1.0, use_rep: str | None = "X_true") -> np.ndarray:
    """Remove a known fraction of the biological signal (cell-type structure and cell cycle).

    Every cell moves towards the global mean of the noise-free biology ``obsm["X_bio"]``; its noise is kept.
    The counterpart of :func:`integrate` for biology conservation.

    Parameters
    ----------
    adata
        Simulated dataset from :func:`~metricscape.sim.simulate_dataset` (uses ``obsm["X_bio"]``).
    strength
        Fraction of the biology removed (0 = unchanged, 1 = no biological structure left).
    use_rep
        Embedding to start from (default: the perfectly integrated data; ``None`` uses ``adata.X``).

    Returns
    -------
    Cells x dims embedding.

    Examples
    --------
    >>> import numpy as np
    >>> import metricscape as ms
    >>> adata = ms.sim.simulate_dataset(n_cells=500)
    >>> emb = ms.sim.attenuate_biology(adata, strength=1.0)
    >>> noise = adata.obsm["X_true"] - adata.obsm["X_bio"]
    >>> bool(np.allclose(emb - emb.mean(0), noise - noise.mean(0), atol=1e-5))
    True
    """
    bio = np.asarray(adata.obsm["X_bio"], dtype=float)
    return _rep(adata, use_rep) - strength * (bio - bio.mean(axis=0))


def knob_embedding(adata: AnnData, bio_signal: float = 1.0, batch_removal: float = 1.0) -> np.ndarray:
    """Integrated embedding controlled by two knobs.

    ``embedding = X - batch_removal * batch offset - (1 - bio_signal) * centred biology``

    - ``bio_signal``: 0 = no biological structure, 1 = biology fully kept;
    - ``batch_removal``: 0 = batches as in the data, 1 = batches perfectly mixed.

    ``(0, 0)`` is the worst integration and ``(1, 1)`` the oracle. Combines :func:`integrate` and
    :func:`attenuate_biology`.

    Parameters
    ----------
    adata
        Simulated dataset from :func:`~metricscape.sim.simulate_dataset`.
    bio_signal, batch_removal
        The two knobs, in ``[0, 1]``.

    Returns
    -------
    Cells x dims embedding.

    Examples
    --------
    >>> import numpy as np
    >>> import metricscape as ms
    >>> adata = ms.sim.simulate_dataset(n_cells=300)
    >>> bool(np.allclose(ms.sim.knob_embedding(adata, 1, 1), adata.obsm["X_true"], atol=1e-5))
    True
    >>> bool(np.allclose(ms.sim.knob_embedding(adata, 1, 0), adata.X, atol=1e-5))
    True
    """
    for name, value in (("bio_signal", bio_signal), ("batch_removal", batch_removal)):
        if not 0 <= value <= 1:
            raise ValueError(f"`{name}` must be in [0, 1], got {value}.")
    bio = np.asarray(adata.obsm["X_bio"], dtype=float)
    shift = np.asarray(adata.obsm["batch_shift"], dtype=float)
    return _rep(adata, None) - batch_removal * shift - (1 - bio_signal) * (bio - bio.mean(axis=0))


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
    >>> adata = ms.sim.simulate_dataset(n_cells=500)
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


# --- evaluation ---------------------------------------------------------------------------------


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
    >>> space = ms.sim.SearchSpace({"batch_effect": (0, 1)}).grid(3).assign(n_cells=500)
    >>> datasets = ms.sim.simulate_space(space)
    >>> {k: adata.shape for k, adata in datasets.items()}
    {'sim_0': (500, 10), 'sim_1': (500, 10), 'sim_2': (500, 10)}
    >>> datasets["sim_2"].uns["search_space"]
    {'batch_effect': 1.0, 'n_cells': 500.0}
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

    >>> adata = ms.sim.simulate_dataset(n_cells=1000)
    >>> datasets = {f"imbalance_{x}": ms.sim.subsample_batches(adata, imbalance=x) for x in (0.0, 0.2, 0.4)}
    >>> methods = {"oracle": ms.sim.integrate, "unintegrated": lambda a: a.X}
    >>> scores = ms.sim.evaluate_datasets(datasets, metrics={"mixing": batch_mixing}, methods=methods)
    >>> scores.round(2)[["dataset_id", "batch_imbalance", "method_id", "metric_value"]]
          dataset_id  batch_imbalance     method_id  metric_value
    0  imbalance_0.0              0.0        oracle          0.50
    1  imbalance_0.0              0.0  unintegrated          0.00
    2  imbalance_0.2              0.2        oracle          0.41
    3  imbalance_0.2              0.2  unintegrated          0.00
    4  imbalance_0.4              0.4        oracle          0.17
    5  imbalance_0.4              0.4  unintegrated          0.00

    Embeddings stay in the AnnData objects:

    >>> list(datasets["imbalance_0.2"].obsm)
    ['X_true', 'batch_shift', 'X_bio', 'X_oracle', 'X_unintegrated']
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
    >>> space = ms.sim.SearchSpace({"batch_effect": (0, 1)}).grid(3).assign(n_cells=300)
    >>> scores = ms.sim.evaluate_space(space, metrics={"mixing": batch_mixing}, methods={"unintegrated": lambda a: a.X})
    >>> scores.round(2)[["dataset_id", "batch_effect", "method_id", "metric_value"]]
      dataset_id  batch_effect     method_id  metric_value
    0      sim_0           0.0  unintegrated          0.49
    1      sim_1           0.5  unintegrated          0.08
    2      sim_2           1.0  unintegrated          0.00
    """
    return evaluate_datasets(simulate_space(space, simulate, seed), metrics, methods)


# --- perturbations of real datasets ----------------------------------------------------------


def _record(adata: AnnData, **params) -> None:
    """Record perturbation parameters in ``adata.uns["perturbation"]`` (accumulating over perturbations)."""
    adata.uns["perturbation"] = {**adata.uns.get("perturbation", {}), **params}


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
    >>> adata = ms.sim.simulate_dataset(n_cells=1000, n_batches=4)
    >>> round(ms.pp.gini(adata.obs["batch"].value_counts()), 2)
    0.0
    >>> sub = ms.sim.subsample_batches(adata, imbalance=0.5)
    >>> sub.n_obs
    368
    >>> round(ms.pp.gini(sub.obs["batch"].value_counts()), 2)
    0.5
    >>> sub.uns["perturbation"]
    {'batch_imbalance': 0.5}
    """
    rng = np.random.default_rng(seed)
    batch = adata.obs[batch_key].to_numpy()
    counts = pd.Series(batch).value_counts()
    profile = batch_sizes(10**6, len(counts), imbalance) / 10**6
    total = (counts.to_numpy() / profile).min()
    target = np.maximum(1, np.floor(profile * total)).astype(int)
    keep = [rng.choice(np.flatnonzero(batch == b), n, replace=False) for b, n in zip(counts.index, target, strict=True)]
    out = adata[np.sort(np.concatenate(keep))].copy()
    _record(out, batch_imbalance=imbalance)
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
    >>> adata = ms.sim.simulate_dataset(n_cells=1000, n_batches=3, cell_type_proportions=[0.25] * 4)
    >>> sub = ms.sim.restrict_cell_types(adata, cell_type_overlap=0.5)
    >>> pd.crosstab(sub.obs["batch"], sub.obs["cell_type"])
    cell_type  ct_0  ct_1  ct_2  ct_3
    batch
    batch_0      84    84     0     0
    batch_1      83     0    83     0
    batch_2       0    83    83    82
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
    >>> import anndata as ad
    >>> import pandas as pd
    >>> import metricscape as ms
    >>> adata = ad.AnnData(obs=pd.DataFrame({"cell_type": ["T_CD4", "T_CD8", "B", "T_CD4"]}, index=list("abcd")))
    >>> ms.sim.coarsen_labels(adata, {"T_CD4": "T", "T_CD8": "T"})
    >>> adata.obs["cell_type_coarse"].tolist()
    ['T', 'T', 'B', 'T']
    >>> adata.uns["perturbation"]
    {'n_coarse_labels': 2}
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
    >>> adata = ms.sim.simulate_dataset(n_cells=600, cell_type_proportions=[0.5, 0.5])
    >>> {cell_type: sub.n_obs for cell_type, sub in sorted(ms.sim.subset_by(adata, "cell_type").items())}
    {'ct_0': 300, 'ct_1': 300}
    >>> ms.sim.subset_by(adata, "cell_type")["ct_1"].uns["perturbation"]
    {'cell_type': 'ct_1'}
    """
    values = adata.obs[key].to_numpy()
    out = {}
    for v in pd.unique(values):
        if (values == v).sum() >= min_cells:
            out[str(v)] = adata[values == v].copy()
            _record(out[str(v)], **{key: str(v)})
    return out


# --- perturbations for axiom checks -------------------------------------------------------------


def _largest(adata: AnnData, key: str) -> str:
    """Most frequent category of ``adata.obs[key]``."""
    return str(adata.obs[key].value_counts().idxmax())


def scale_cells(adata: AnnData, factor: int = 2, jitter: float = 0.0, seed: int | None = 0) -> AnnData:
    """Copy every cell ``factor`` times, keeping all proportions (the homogeneity test).

    Parameters
    ----------
    adata
        Annotated data matrix.
    factor
        Number of copies of every cell.
    jitter
        Standard deviation of Gaussian noise added to the copies of ``X`` and every ``obsm`` entry (0 = exact
        copies).
    seed
        Random seed for ``jitter``.

    Returns
    -------
    Enlarged copy of ``adata``, with ``factor`` recorded in ``uns["perturbation"]["scale_factor"]``.

    Examples
    --------
    >>> import metricscape as ms
    >>> adata = ms.sim.simulate_dataset(n_cells=100)
    >>> big = ms.sim.scale_cells(adata, factor=3)
    >>> (
    ...     big.n_obs,
    ...     big.obs["cell_type"]
    ...     .value_counts(normalize=True)
    ...     .equals(adata.obs["cell_type"].value_counts(normalize=True)),
    ... )
    (300, True)
    """
    import anndata as ad

    rng = np.random.default_rng(seed)
    copies = []
    for i in range(int(factor)):
        part = adata.copy()
        part.obs_names = [f"{name}-{i}" for name in adata.obs_names]
        if i > 0 and jitter > 0:
            part.X = np.asarray(part.X) + rng.normal(0, jitter, part.shape)
            for key in part.obsm:
                emb = np.asarray(part.obsm[key])
                part.obsm[key] = emb + rng.normal(0, jitter, emb.shape)
        copies.append(part)
    out = ad.concat(copies, uns_merge="first")
    out.uns = dict(adata.uns)
    _record(out, scale_factor=int(factor))
    return out


def split_batch(
    adata: AnnData, batch: str | None = None, n_splits: int = 2, batch_key: str = "batch", seed: int | None = 0
) -> AnnData:
    """Randomly split one batch into technical replicates with no difference between them (batch clones).

    Parameters
    ----------
    adata
        Annotated data matrix.
    batch
        Batch to split (default: the largest).
    n_splits
        Number of replicates.
    batch_key
        Batch column in ``adata.obs``.
    seed
        Random seed.

    Returns
    -------
    Copy of ``adata`` with the new batch labels ``<batch>.0``, ``<batch>.1``, ...; the split batch is recorded in
    ``uns["perturbation"]["split_batch"]``. The data are unchanged.

    Examples
    --------
    >>> import metricscape as ms
    >>> adata = ms.sim.simulate_dataset(n_cells=1000)
    >>> ms.sim.split_batch(adata, "batch_0").obs["batch"].value_counts().sort_index().tolist()
    [250, 250, 500]
    """
    batch = _largest(adata, batch_key) if batch is None else batch
    out = adata.copy()
    labels = out.obs[batch_key].astype(str).to_numpy()
    idx = np.flatnonzero(labels == batch)
    parts = np.random.default_rng(seed).permutation(np.arange(len(idx)) % n_splits)
    labels[idx] = [f"{batch}.{p}" for p in parts]
    out.obs[batch_key] = pd.Categorical(labels)
    _record(out, split_batch=batch)
    return out


def split_label_clones(
    adata: AnnData, label: str | None = None, n_splits: int = 2, label_key: str = "cell_type", seed: int | None = 0
) -> AnnData:
    """Randomly split one label into indistinguishable sub-labels (label clones).

    Parameters
    ----------
    adata
        Annotated data matrix.
    label
        Label to split (default: the most frequent).
    n_splits
        Number of clones.
    label_key
        Label column in ``adata.obs``.
    seed
        Random seed.

    Returns
    -------
    Copy of ``adata`` with the new labels ``<label>.0``, ``<label>.1``, ...; the split label is recorded in
    ``uns["perturbation"]["split_label"]``. The data are unchanged.

    Examples
    --------
    >>> import metricscape as ms
    >>> adata = ms.sim.simulate_dataset(n_cells=1000, cell_type_proportions=[0.5, 0.5])
    >>> ms.sim.split_label_clones(adata, "ct_0").obs["cell_type"].value_counts().sort_index().tolist()
    [250, 250, 500]
    """
    label = _largest(adata, label_key) if label is None else label
    out = adata.copy()
    labels = out.obs[label_key].astype(str).to_numpy()
    idx = np.flatnonzero(labels == label)
    parts = np.random.default_rng(seed).permutation(np.arange(len(idx)) % n_splits)
    labels[idx] = [f"{label}.{p}" for p in parts]
    out.obs[label_key] = pd.Categorical(labels)
    _record(out, split_label=label)
    return out


def _set_true(adata: AnnData, new_true: np.ndarray) -> None:
    """Replace the perfectly integrated data and rebuild ``X`` with the unchanged batch offsets."""
    adata.obsm["X_true"] = new_true.astype(np.float32)
    adata.X = (new_true + np.asarray(adata.obsm["batch_shift"], dtype=float)).astype(np.float32)


def change_density(
    adata: AnnData, label: str | None = None, factor: float = 2.5, label_key: str = "cell_type"
) -> AnnData:
    """Make one cell type denser (``factor < 1``) or more diffuse (``factor > 1``) in a simulated dataset.

    Cells of the label move away from (or towards) their centroid in the perfectly integrated data; the batch
    offsets, cell counts and batch proportions are kept, so the dataset changes, not a method's output.

    Parameters
    ----------
    adata
        Simulated dataset from :func:`~metricscape.sim.simulate_dataset`.
    label
        Cell type to change (default: the most frequent).
    factor
        Factor applied to every cell's distance from the centroid.
    label_key
        Label column in ``adata.obs``.

    Returns
    -------
    Changed copy of ``adata``; label and factor are recorded in ``uns["perturbation"]``.

    Examples
    --------
    >>> import numpy as np
    >>> import metricscape as ms
    >>> adata = ms.sim.simulate_dataset(n_cells=500)
    >>> diffuse = ms.sim.change_density(adata, "ct_0", factor=2.0)
    >>> idx = (adata.obs["cell_type"] == "ct_0").to_numpy()
    >>> spread = lambda X: float((X[idx] - X[idx].mean(0)).std())
    >>> round(spread(diffuse.obsm["X_true"]) / spread(adata.obsm["X_true"]), 2)
    2.0
    """
    label = _largest(adata, label_key) if label is None else label
    out = adata.copy()
    true = np.asarray(out.obsm["X_true"], dtype=float).copy()
    idx = (out.obs[label_key].astype(str) == label).to_numpy()
    centre = true[idx].mean(axis=0)
    true[idx] = centre + factor * (true[idx] - centre)
    _set_true(out, true)
    _record(out, density_label=label, density_factor=factor)
    return out


def change_shape(
    adata: AnnData,
    label: str | None = None,
    stretch: float = 4.0,
    bend: float = 0.15,
    label_key: str = "cell_type",
    seed: int | None = 0,
) -> AnnData:
    """Stretch one cell type into an elongated, curved structure (trajectory-like) in a simulated dataset.

    Along a random direction ``u`` the cells are stretched by ``stretch`` and bent along a second direction
    ``v`` by ``bend * t ** 2`` (``t``: position along ``u``). Batch offsets and proportions are kept, so the
    dataset changes, not a method's output.

    Parameters
    ----------
    adata
        Simulated dataset from :func:`~metricscape.sim.simulate_dataset`.
    label
        Cell type to change (default: the most frequent).
    stretch
        Factor applied along the long axis.
    bend
        Curvature of the bend.
    label_key
        Label column in ``adata.obs``.
    seed
        Random seed for the directions.

    Returns
    -------
    Changed copy of ``adata``; label, stretch and bend are recorded in ``uns["perturbation"]``.

    Examples
    --------
    >>> import numpy as np
    >>> import metricscape as ms
    >>> adata = ms.sim.simulate_dataset(n_cells=500)
    >>> long = ms.sim.change_shape(adata, "ct_0", stretch=4.0, bend=0.0)
    >>> idx = (adata.obs["cell_type"] == "ct_0").to_numpy()
    >>> sv = np.linalg.svd(long.obsm["X_true"][idx] - long.obsm["X_true"][idx].mean(0), compute_uv=False)
    >>> bool(sv[0] / sv[1] > 3)
    True
    """
    label = _largest(adata, label_key) if label is None else label
    out = adata.copy()
    true = np.asarray(out.obsm["X_true"], dtype=float).copy()
    idx = (out.obs[label_key].astype(str) == label).to_numpy()
    u, v = np.linalg.qr(np.random.default_rng(seed).normal(size=(true.shape[1], 2)))[0].T
    centre = true[idx].mean(axis=0)
    local = true[idx] - centre
    t = local @ u
    true[idx] = centre + local + (stretch - 1) * t[:, None] * u + bend * (stretch * t)[:, None] ** 2 * v
    _set_true(out, true)
    _record(out, shape_label=label, shape_stretch=stretch, shape_bend=bend)
    return out


def transform_embedding(
    X, rotate: bool = True, scale: float = 1.0, shift: float = 0.0, seed: int | None = 0
) -> np.ndarray:
    """Rotate (or reflect), rescale and shift an embedding.

    Parameters
    ----------
    X
        Cells x dims embedding (dense or sparse).
    rotate
        Apply a random orthogonal transformation (rotation or reflection).
    scale
        Factor multiplying all coordinates.
    shift
        Length of a random translation vector.
    seed
        Random seed.

    Returns
    -------
    Transformed dense embedding; pairwise distances are multiplied by ``scale`` and otherwise kept.

    Examples
    --------
    >>> import numpy as np
    >>> import metricscape as ms
    >>> from scipy.spatial.distance import pdist
    >>> X = np.random.default_rng(0).normal(size=(50, 5))
    >>> Y = ms.sim.transform_embedding(X, scale=10, shift=3)
    >>> bool(np.allclose(pdist(Y), 10 * pdist(X)))
    True
    """
    X = X.toarray() if hasattr(X, "toarray") else np.asarray(X, dtype=float)
    rng = np.random.default_rng(seed)
    out = X @ np.linalg.qr(rng.normal(size=(X.shape[1], X.shape[1])))[0] if rotate else X.copy()
    direction = rng.normal(size=X.shape[1])
    return scale * out + shift * direction / np.linalg.norm(direction)


def change_dimensions(X, n_dims: int, noise: float = 1.0, seed: int | None = 0) -> np.ndarray:
    """Change the number of embedding dimensions.

    More dimensions: append dimensions of pure Gaussian noise (standard deviation ``noise``), as an embedding
    with more latent dimensions than signal would have. Fewer dimensions: keep the top principal components.

    Parameters
    ----------
    X
        Cells x dims embedding (dense or sparse).
    n_dims
        Target number of dimensions.
    noise
        Standard deviation of the appended noise dimensions.
    seed
        Random seed.

    Returns
    -------
    Dense cells x ``n_dims`` embedding.

    Examples
    --------
    >>> import numpy as np
    >>> import metricscape as ms
    >>> X = np.random.default_rng(0).normal(size=(50, 10))
    >>> ms.sim.change_dimensions(X, 30).shape, ms.sim.change_dimensions(X, 3).shape
    ((50, 30), (50, 3))
    """
    X = X.toarray() if hasattr(X, "toarray") else np.asarray(X, dtype=float)
    if n_dims >= X.shape[1]:
        extra = np.random.default_rng(seed).normal(0, noise, (X.shape[0], n_dims - X.shape[1]))
        return np.hstack([X, extra])
    centred = X - X.mean(axis=0)
    return centred @ np.linalg.svd(centred, full_matrices=False)[2][:n_dims].T
