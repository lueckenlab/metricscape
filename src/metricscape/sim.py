"""Real and simulated search spaces over which metrics are explored.

A *search space* is a table with one row per point (e.g. a dataset) and one column per
covariate (e.g. batch imbalance). A real space comes from dataset metadata; a simulated
space is sampled from parameter ranges. Metric behaviour over a simulated space is either

- generated directly from a response function (:func:`simulate_scores`), or
- measured by simulating data with known ground truth (:func:`simulate_dataset`), integrating
  it with method surrogates (:func:`integrate`, :func:`overcorrect`, :func:`drift_islands`) and
  controls (:mod:`metricscape.controls`), and scoring it with user metrics (:func:`evaluate_space`).

Perturbations of real datasets (:func:`subsample_batches`, :func:`pseudo_batches`,
:func:`restrict_cell_types`, :func:`coarsen_labels`, :func:`subset_by`) vary one dataset
property while holding the rest of the dataset fixed.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from . import controls as _controls
from .pp import gini


class SearchSpace:
    """Named covariate ranges defining a simulated search space.

    Parameters
    ----------
    ranges
        Mapping covariate name -> ``(low, high)`` bounds.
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


@dataclass
class SimulatedData:
    """A simulated dataset with known ground truth.

    Attributes
    ----------
    X
        Observed cells x dims matrix (biology + batch effects + noise).
    obs
        Per-cell ``batch``, ``batch_group`` (site the batch is nested in), ``cell_type`` and
        ``cell_type_fine`` (sub-type) annotations.
    batch_shift
        Per-cell additive batch effect (batch + group component); ``X - batch_shift`` is the
        perfectly integrated data.
    params
        Parameters used for the simulation.
    """

    X: np.ndarray
    obs: pd.DataFrame
    batch_shift: np.ndarray
    params: dict[str, Any] = field(default_factory=dict)

    @property
    def X_true(self) -> np.ndarray:
        """Data without batch effects (oracle integration)."""
        return self.X - self.batch_shift

    def to_anndata(self):
        """Convert to :class:`anndata.AnnData` (requires ``anndata``), storing ``X_true`` in ``obsm``."""
        import anndata as ad  # type: ignore[import-not-found]

        return ad.AnnData(
            X=self.X, obs=self.obs.copy(), obsm={"X_true": self.X_true}, uns={"sim_params": dict(self.params)}
        )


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
    cell_type_sep: float = 5.0,
    subtype_sep: float = 1.0,
    noise: float = 1.0,
    seed: int | None = 0,
) -> SimulatedData:
    """Simulate a Gaussian-mixture dataset with controllable batch structure.

    Each cell is ``cell type mean + sub-type offset + group shift + batch shift + noise``.
    The parameters map onto the dataset properties discussed for scIB-type metrics:

    - ``batch_imbalance``: Gini coefficient of batch sizes (see :func:`batch_sizes`);
    - ``n_groups`` / ``group_effect``: batches are nested in groups (e.g. sites) sharing a
      shift, giving *nested batch effects* when ``group_effect >> batch_effect``;
    - ``cell_type_overlap``: fraction of cell types present in each batch (``< 1`` creates
      batch-specific cell types / partial overlap);
    - ``n_subtypes`` / ``subtype_sep``: within-cell-type structure, i.e. annotation
      granularity (``cell_type`` is coarse, ``cell_type_fine`` resolves sub-types).

    Integer parameters may be passed as floats (e.g. from :meth:`SearchSpace.sample`).

    Parameters
    ----------
    n_cells, n_batches, n_cell_types, n_subtypes, n_dims, n_groups
        Sizes; rounded to integers.
    batch_effect, group_effect
        Standard deviation of per-batch and per-group shift vectors.
    cell_type_sep, subtype_sep, noise
        Standard deviation of cell-type means, sub-type offsets and per-cell noise.
    seed
        Random seed.

    Returns
    -------
    The simulated dataset.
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

    parts: list[list[np.ndarray]] = [[], [], [], []]
    for b, size in enumerate(sizes):
        present = (b + np.arange(k)) % n_cell_types
        for part, values in zip(
            parts,
            (
                np.full(size, b),
                np.full(size, b % n_groups),
                rng.choice(present, size),
                rng.integers(0, n_subtypes, size),
            ),
            strict=True,
        ):
            part.append(values)
    batch, group, ct, sub = (np.concatenate(p) for p in parts)

    shift = group_shift[group] + b_shift[batch]
    X = ct_means[ct] + sub_offsets[ct, sub] + shift + rng.normal(0, noise, (len(ct), n_dims))
    obs = pd.DataFrame(
        {
            "batch": pd.Categorical([f"batch_{b}" for b in batch]),
            "batch_group": pd.Categorical([f"group_{g}" for g in group]),
            "cell_type": pd.Categorical([f"ct_{c}" for c in ct]),
            "cell_type_fine": pd.Categorical([f"ct_{c}.{s}" for c, s in zip(ct, sub, strict=True)]),
        }
    )
    return SimulatedData(X=X, obs=obs, batch_shift=shift, params=params)


# --- method surrogates -----------------------------------------------------------------------


def integrate(data: SimulatedData, strength: float = 1.0, nested_only: bool = False) -> np.ndarray:
    """Remove a fraction of the known batch effect (dose-response surrogate of a method).

    Parameters
    ----------
    data
        Simulated dataset.
    strength
        0 = unintegrated, 1 = oracle integration.
    nested_only
        Only remove the within-group batch component, leaving group (site) effects in place:
        a partially successful integration under nested batch effects.
    """
    shift = data.batch_shift
    if nested_only:
        shift = shift.copy()
        groups = data.obs["batch_group"].to_numpy()
        for g in pd.unique(groups):
            idx = groups == g
            shift[idx] = data.batch_shift[idx] - data.batch_shift[idx].mean(axis=0)
    return data.X - strength * shift


def overcorrect(X: np.ndarray, labels, strength: float = 1.0) -> np.ndarray:
    """Pull cells towards their label centroid, erasing within-label variation.

    ``strength=1`` collapses each label to a point, the limit of label-supervised methods
    (and of the positive control :func:`metricscape.controls.embed_cell_types`); use coarse
    labels to also erase sub-types.
    """
    X = np.asarray(X, dtype=float)
    labels = np.asarray(labels)
    out = X.copy()
    for lab in pd.unique(labels):
        idx = labels == lab
        out[idx] = X[idx] + strength * (X[idx].mean(axis=0) - X[idx])
    return out


def drift_islands(X: np.ndarray, labels, scale: float | None = None, seed: int | None = 0) -> np.ndarray:
    """Move each label's cells to a random location, keeping within-label structure.

    Mimics the *Islander* failure mode (Wang et al., 2025): clusters stay pure and
    batch-mixed, but relationships between cell types become arbitrary.

    Parameters
    ----------
    scale
        Standard deviation of the new centroids (default: that of the original centroids).
    """
    rng = np.random.default_rng(seed)
    X = np.asarray(X, dtype=float)
    labels = np.asarray(labels)
    uniq = pd.unique(labels)
    centroids = np.stack([X[labels == lab].mean(axis=0) for lab in uniq])
    scale = centroids.std() if scale is None else scale
    out = X.copy()
    for lab, c in zip(uniq, centroids, strict=True):
        idx = labels == lab
        out[idx] = X[idx] - c + rng.normal(0, scale, X.shape[1])
    return out


def control_methods(
    batch_key: str = "batch", label_key: str = "cell_type", n_comps: int = 50
) -> dict[str, Callable[[SimulatedData], np.ndarray]]:
    """OpenProblems control methods as ``data -> embedding`` callables for :func:`evaluate_space`."""

    def make(name):
        return lambda d: _controls.run_controls(
            d.X, d.obs, batch_key, label_key, controls=[name], n_comps=min(n_comps, d.X.shape[1])
        )[name]

    return {name: make(name) for name in _controls.CONTROL_TYPES}


def evaluate_space(
    space: pd.DataFrame,
    metrics: Mapping[str, Callable[[np.ndarray, pd.DataFrame], float]],
    methods: Mapping[str, Callable[[SimulatedData], np.ndarray]] | None = None,
    simulate: Callable[..., SimulatedData] = simulate_dataset,
    seed: int | None = 0,
) -> pd.DataFrame:
    """Simulate a dataset per search-space point, integrate it and compute metrics.

    Parameters
    ----------
    space
        Search-space points; each column is passed to ``simulate`` as a keyword argument.
    metrics
        Mapping metric id -> ``f(embedding, obs) -> float`` (e.g. wrappers of ``scib-metrics``).
    methods
        Mapping method id -> ``f(data) -> embedding``. Defaults to the oracle
        (:func:`integrate`), the unintegrated data and :func:`control_methods`.
    simulate
        Dataset simulator taking the covariates and ``seed``.
    seed
        Base seed; point ``i`` uses ``seed + i``.

    Returns
    -------
    Long score table (see :data:`~metricscape.io.SCORE_COLUMNS`) merged with the covariates.
    """
    if methods is None:
        methods = {"oracle": integrate, "unintegrated": lambda d: d.X, **control_methods()}
    base = space.reset_index(drop=True)
    rows = []
    for i, (_, row) in enumerate(base.iterrows()):
        point = {str(k): v for k, v in row.items()}
        data = simulate(**point, seed=None if seed is None else seed + i)
        for method, fn in methods.items():
            emb = fn(data)
            for metric, mfn in metrics.items():
                rows.append(
                    {
                        "dataset_id": f"sim_{i}",
                        "method_id": method,
                        "metric_id": metric,
                        **point,
                        "metric_value": float(mfn(emb, data.obs)),
                    }
                )
    return pd.DataFrame(rows)


# --- perturbations of real datasets ----------------------------------------------------------


def subsample_batches(batch, imbalance: float, seed: int | None = 0) -> np.ndarray:
    """Downsample cells so batch sizes reach a target Gini coefficient.

    Batch sizes are set to the power-law profile of :func:`batch_sizes`, scaled to the
    largest size reachable without upsampling; batches keep their size rank.

    Parameters
    ----------
    batch
        Batch label per cell.
    imbalance
        Target Gini coefficient.

    Returns
    -------
    Sorted indices of the cells to keep.
    """
    rng = np.random.default_rng(seed)
    counts = pd.Series(np.asarray(batch)).value_counts()
    profile = batch_sizes(10**6, len(counts), imbalance) / 10**6
    total = (counts.to_numpy() / profile).min()
    target = np.maximum(1, np.floor(profile * total)).astype(int)
    batch = np.asarray(batch)
    keep = [rng.choice(np.flatnonzero(batch == b), n, replace=False) for b, n in zip(counts.index, target, strict=True)]
    return np.sort(np.concatenate(keep))


def pseudo_batches(n_cells: int, n_batches: int = 2, imbalance: float = 0.0, seed: int | None = 0) -> np.ndarray:
    """Random batch labels without any batch effect (null scenario).

    A well-calibrated metric should report perfect mixing and integration methods should
    leave the data unchanged (Antonsson & Melsted, 2025).
    """
    sizes = batch_sizes(n_cells, n_batches, imbalance)
    labels = np.repeat([f"pseudo_{i}" for i in range(len(sizes))], sizes)
    return np.random.default_rng(seed).permutation(labels)


def restrict_cell_types(batch, labels, cell_type_overlap: float, seed: int | None = 0) -> np.ndarray:
    """Drop cell types from batches so each batch keeps a fraction of its cell types.

    Creates partial cell-type overlap between batches (the iLISI/kBET failure case) in a real
    dataset. Every cell type is kept in at least one batch.

    Returns
    -------
    Sorted indices of the cells to keep.
    """
    rng = np.random.default_rng(seed)
    batch, labels = np.asarray(batch), np.asarray(labels)
    keep_pairs = set()
    for b in pd.unique(batch):
        types = pd.unique(labels[batch == b])
        k = max(1, int(round(cell_type_overlap * len(types))))
        keep_pairs |= {(b, t) for t in rng.choice(types, k, replace=False)}
    for t in pd.unique(labels):
        if not any(p[1] == t for p in keep_pairs):
            keep_pairs.add((rng.choice(pd.unique(batch[labels == t])), t))
    mask = np.array([(b, t) in keep_pairs for b, t in zip(batch, labels, strict=True)])
    return np.flatnonzero(mask)


def coarsen_labels(labels, mapping: Mapping[str, str]) -> np.ndarray:
    """Map fine labels to coarser ones (unmapped labels are kept), to vary annotation granularity."""
    return pd.Series(np.asarray(labels)).map(lambda x: mapping.get(x, x)).to_numpy()


def subset_by(obs: pd.DataFrame, key: str, min_cells: int = 0) -> dict[str, np.ndarray]:
    """Split a dataset into sub-datasets by a biological covariate (e.g. lineage, tissue).

    Augments a benchmark with more, smaller datasets that span a wider range of dataset
    properties.

    Returns
    -------
    Mapping category -> indices of its cells, for categories with at least ``min_cells`` cells.
    """
    values = obs[key].to_numpy()
    out = {str(v): np.flatnonzero(values == v) for v in pd.unique(values)}
    return {k: v for k, v in out.items() if len(v) >= min_cells}
