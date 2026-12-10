"""Real and simulated search spaces over which metrics are explored.

A *search space* is a table with one row per point (e.g. a dataset) and one column per
covariate (e.g. batch imbalance). A real space comes from dataset metadata; a simulated
space is sampled from parameter ranges. Metric behaviour over a simulated space is either

- generated directly from a response function (:func:`~metricscape.sim.simulate_scores`), or
- measured on simulated datasets with a known biological signal and batch effect
  (:func:`~metricscape.sim.simulate_dataset`), integrated by method surrogates with known quality
  (:func:`~metricscape.sim.integrate`, :func:`~metricscape.sim.remove_biology`,
  :func:`~metricscape.sim.overcorrect`, :func:`~metricscape.sim.drift_islands`) and scored with user metrics (:func:`~metricscape.sim.evaluate_datasets`,
  :func:`~metricscape.sim.evaluate_space`).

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


# --- simulated datasets with a known biological signal and batch effect -----------------------

#: Distance between any two cell-type centres (in units of ``noise``).
CELL_TYPE_DISTANCE = 8.0

#: Distance between any two batch centres in the unintegrated data (in units of ``noise``).
BATCH_DISTANCE = 8.0
# Both are large enough that almost no nearest neighbours come from another cell type or (unintegrated) batch.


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
    proportions = np.asarray(cell_type_proportions, dtype=float)
    if proportions.ndim != 1 or (proportions < 0).any() or not np.isclose(proportions.sum(), 1):
        raise ValueError(f"`cell_type_proportions` must be non-negative and sum to 1, got {cell_type_proportions}.")
    n_types = len(proportions)
    types = rng.permutation(np.repeat(np.arange(n_types), _exact_counts(proportions, n_cells)))
    centres = _simplex(n_types, CELL_TYPE_DISTANCE, n_dims, rng)
    labels = np.array([f"ct_{t}" for t in range(n_types)])[types]
    return centres[types], {"cell_type": labels}, types


#: Biological structures for :func:`simulate_dataset`. Each generator takes ``(n_cells, n_dims, rng, **settings)``
#: and returns ``(coordinates, {obs column: labels}, groups)``.
STRUCTURES: dict[str, Callable[..., tuple[np.ndarray, dict[str, np.ndarray], np.ndarray]]] = {
    "cell_type": _cell_type_structure,
}


def assign_batches(groups: np.ndarray, n_batches: int, composition: float, rng: np.random.Generator) -> np.ndarray:
    """Assign cells to batches, optionally moving the **last group** into batch 0.

    Every group is split evenly across batches. ``composition`` (0-1) then moves cells of the last group
    (the highest group index) into batch 0, so that a share ``1 / n_batches + composition * (1 - 1 / n_batches)``
    of them is there: at 0 they are evenly split, at 1 they are all in batch 0. The random numbers are drawn
    before ``composition`` is used, so raising it only moves more of these cells and leaves all others in place.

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

    for g in np.unique(groups):
        cells = np.flatnonzero(groups == g)
        batch[cells] = _ranks(order[cells]) % n_batches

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
    composition: float = 0.0,
    seed: int | None = 0,
    cell_type_proportions: tuple[float, ...] | list[float] = (0.3, 0.3, 0.3, 0.1),
) -> AnnData:
    """Simulate unintegrated data with a known biological signal and a known batch effect.

    ``X = biology + batch shift + noise``

    - biology: every cell sits on its cell type's centre, all centres :data:`CELL_TYPE_DISTANCE` apart;
    - batch shift: every cell is moved by its batch's offset, all batches :data:`BATCH_DISTANCE` apart.

    Both parts are stored, so method surrogates can remove a known fraction of them:
    :func:`integrate` removes the batch shift (``strength`` 0 = unintegrated, 1 = batches perfectly mixed) and
    :func:`remove_biology` removes the biology (0 = cell types separated, 1 = no cell-type structure).
    All randomness comes from ``seed``.

    Parameters
    ----------
    structure
        Biological structure, a key of :data:`STRUCTURES` (only ``"cell_type"`` for now).
    n_cells, n_batches, n_dims
        Sizes.
    noise
        Standard deviation of the per-cell noise.
    composition
        How batch-specific the last cell type is, in ``[0, 1]``: 0 = shared evenly by all batches,
        1 = only in batch 0 (see :func:`assign_batches`).
    seed
        Random seed.
    cell_type_proportions
        Proportion of each cell type; its length is the number of types (``"cell_type"`` only).

    Returns
    -------
    AnnData with the unintegrated data in ``X``, the perfectly integrated data (biology + noise) in
    ``obsm["X_true"]``, the per-cell batch shift and biology in ``obsm["batch_shift"]`` and ``obsm["bio_shift"]``,
    ``batch`` and ``cell_type`` in ``obs`` and the inputs in ``uns["sim_params"]``.

    Examples
    --------
    >>> import numpy as np
    >>> import metricscape as ms
    >>> adata = ms.sim.simulate_dataset(n_cells=1000, seed=0)
    >>> adata.shape
    (1000, 10)
    >>> list(adata.obsm)
    ['X_true', 'batch_shift', 'bio_shift']
    >>> adata.obs["cell_type"].value_counts().sort_index().tolist()
    [300, 300, 300, 100]

    Half-integrated data with weakened cell types:

    >>> adata.obsm["X_half_integrated"] = ms.sim.integrate(adata, strength=0.5)
    >>> emb = ms.sim.remove_biology(adata, strength=0.5, use_rep="X_half_integrated")
    >>> expected = adata.obsm["X_true"] + 0.5 * adata.obsm["batch_shift"] - 0.5 * adata.obsm["bio_shift"]
    >>> bool(np.allclose(emb, expected, atol=1e-5))
    True
    """
    params = dict(locals())
    if structure not in STRUCTURES:
        raise ValueError(f"Unknown structure {structure!r}; available: {sorted(STRUCTURES)}.")
    n_cells, n_batches, n_dims = int(n_cells), int(n_batches), int(n_dims)

    # each part from its own stream of the seed
    bio_rng, batch_rng, offset_rng, noise_rng = (
        np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(4)
    )
    biology, annotation, groups = STRUCTURES[structure](
        n_cells, n_dims, bio_rng, cell_type_proportions=cell_type_proportions
    )
    batch = assign_batches(groups, n_batches, composition, batch_rng)
    batch_shift = _simplex(n_batches, BATCH_DISTANCE, n_dims, offset_rng)[batch]
    cell_noise = noise_rng.normal(size=(n_cells, n_dims)) * noise

    obs = pd.DataFrame(
        {"batch": pd.Categorical([f"batch_{b}" for b in batch])}
        | {column: pd.Categorical(labels) for column, labels in annotation.items()},
        index=[f"cell_{i}" for i in range(n_cells)],
    )
    adata = AnnData(
        X=(biology + batch_shift + cell_noise).astype(np.float32),
        obs=obs,
        var=pd.DataFrame(index=[f"dim_{i}" for i in range(n_dims)]),
        uns={"sim_params": params},
    )
    adata.obsm["X_true"] = (biology + cell_noise).astype(np.float32)
    adata.obsm["batch_shift"] = batch_shift.astype(np.float32)
    adata.obsm["bio_shift"] = biology.astype(np.float32)
    return adata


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
    >>> adata = ms.sim.simulate_dataset(n_cells=500, n_batches=4)
    >>> bool(np.allclose(ms.sim.integrate(adata), adata.obsm["X_true"], atol=1e-5))
    True
    >>> bool(np.allclose(ms.sim.integrate(adata, strength=0), adata.X))
    True

    With batches nested in two groups (sites) and ``nested_only``, the group effect remains:

    >>> sites = {"batch_0": "group_0", "batch_1": "group_0", "batch_2": "group_1", "batch_3": "group_1"}
    >>> adata.obs["batch_group"] = adata.obs["batch"].map(sites)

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
    labels to also erase finer structure.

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

    Every cell type collapses to a point, erasing all variation within it:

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


def remove_biology(adata: AnnData, strength: float = 1.0, use_rep: str | None = None) -> np.ndarray:
    """Remove a fraction of the known biological signal (surrogate of a method that loses biology).

    Parameters
    ----------
    adata
        Simulated dataset from :func:`~metricscape.sim.simulate_dataset` (uses ``obsm["bio_shift"]``).
    strength
        0 = biology kept, 1 = no cell-type structure left.
    use_rep
        Embedding in ``adata.obsm`` to start from (``None`` uses ``adata.X``), e.g. the output of
        :func:`~metricscape.sim.integrate` to combine both surrogates.

    Returns
    -------
    Cells x dims embedding.

    Examples
    --------
    >>> import numpy as np
    >>> import metricscape as ms
    >>> adata = ms.sim.simulate_dataset(n_cells=500)
    >>> no_biology = ms.sim.remove_biology(adata, use_rep="X_true")
    >>> bool(np.allclose(no_biology, adata.obsm["X_true"] - adata.obsm["bio_shift"], atol=1e-5))
    True
    """
    return _rep(adata, use_rep) - strength * np.asarray(adata.obsm["bio_shift"], dtype=float)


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
    >>> space = ms.sim.SearchSpace({"noise": (1, 3)}).grid(3).assign(n_cells=500)
    >>> datasets = ms.sim.simulate_space(space)
    >>> {k: adata.shape for k, adata in datasets.items()}
    {'sim_0': (500, 10), 'sim_1': (500, 10), 'sim_2': (500, 10)}
    >>> datasets["sim_2"].uns["search_space"]
    {'noise': 3.0, 'n_cells': 500.0}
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

    >>> adata = ms.sim.simulate_dataset(n_cells=1000, n_batches=4)
    >>> datasets = {f"imbalance_{x}": ms.sim.subsample_batches(adata, imbalance=x) for x in (0.0, 0.3, 0.6)}
    >>> scores = ms.sim.evaluate_datasets(
    ...     datasets,
    ...     metrics={"mixing": batch_mixing},
    ...     methods={"oracle": ms.sim.integrate, "unintegrated": lambda a: a.X},
    ... )
    >>> scores.round(2)[["dataset_id", "batch_imbalance", "method_id", "metric_value"]]
          dataset_id  batch_imbalance     method_id  metric_value
    0  imbalance_0.0              0.0        oracle          0.76
    1  imbalance_0.0              0.0  unintegrated          0.00
    2  imbalance_0.3              0.3        oracle          0.68
    3  imbalance_0.3              0.3  unintegrated          0.00
    4  imbalance_0.6              0.6        oracle          0.34
    5  imbalance_0.6              0.6  unintegrated          0.05

    Embeddings stay in the AnnData objects:

    >>> list(datasets["imbalance_0.3"].obsm)
    ['X_true', 'batch_shift', 'bio_shift', 'X_oracle', 'X_unintegrated']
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
    >>> space = ms.sim.SearchSpace({"noise": (1, 5)}).grid(3).assign(n_cells=300)
    >>> scores = ms.sim.evaluate_space(
    ...     space,
    ...     metrics={"mixing": batch_mixing},
    ...     methods={"oracle": ms.sim.integrate, "unintegrated": lambda a: a.X},
    ... )
    >>> scores.round(2)[["dataset_id", "noise", "method_id", "metric_value"]]
      dataset_id  noise     method_id  metric_value
    0      sim_0    1.0        oracle          0.49
    1      sim_0    1.0  unintegrated          0.00
    2      sim_1    3.0        oracle          0.52
    3      sim_1    3.0  unintegrated          0.21
    4      sim_2    5.0        oracle          0.51
    5      sim_2    5.0  unintegrated          0.36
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
