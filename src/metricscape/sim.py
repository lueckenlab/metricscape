"""Real and simulated search spaces over which metrics are explored.

A *search space* is a table with one row per point (e.g. a dataset) and one column per
covariate (e.g. batch imbalance). A real space comes from dataset metadata; a simulated
space is sampled from parameter ranges. Metric behaviour over a simulated space is either

- generated directly from a response function (:func:`~metricscape.sim.simulate_scores`), or
- measured by simulating data with known ground truth (:func:`~metricscape.sim.simulate_dataset`), integrating
  it with method surrogates (:func:`~metricscape.sim.integrate`, :func:`~metricscape.sim.overcorrect`, :func:`~metricscape.sim.drift_islands`) and
  controls (:mod:`metricscape.controls`), and scoring it with user metrics (:func:`~metricscape.sim.evaluate_space`).

Perturbations of real datasets (:func:`~metricscape.sim.subsample_batches`, :func:`~metricscape.sim.pseudo_batches`,
:func:`~metricscape.sim.restrict_cell_types`, :func:`~metricscape.sim.coarsen_labels`, :func:`~metricscape.sim.subset_by`) vary one dataset
property while holding the rest of the dataset fixed.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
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


class SimulatedData:
    """A simulated dataset with known ground truth.

    Parameters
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

    Examples
    --------
    >>> import numpy as np
    >>> import metricscape as ms
    >>> data = ms.sim.simulate_dataset(n_cells=500, batch_effect=3)
    >>> data.X.shape
    (500, 10)

    ``X_true`` is the oracle integration with batch effects removed:

    >>> bool(np.allclose(data.X_true, data.X - data.batch_shift))
    True
    >>> data.obs.head(3)
         batch batch_group cell_type cell_type_fine
    0  batch_0     group_0      ct_1         ct_1.0
    1  batch_0     group_0      ct_3         ct_3.0
    2  batch_0     group_0      ct_2         ct_2.0
    """

    def __init__(self, X: np.ndarray, obs: pd.DataFrame, batch_shift: np.ndarray, params: dict[str, Any] | None = None):
        self.X = X
        self.obs = obs
        self.batch_shift = batch_shift
        self.params = {} if params is None else params

    def __repr__(self) -> str:
        return f"SimulatedData(n_cells={self.X.shape[0]}, n_dims={self.X.shape[1]}, obs={list(self.obs.columns)})"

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

    - ``batch_imbalance``: Gini coefficient of batch sizes (see :func:`~metricscape.sim.batch_sizes`);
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
    batch_imbalance
        Target Gini coefficient of batch sizes.
    cell_type_overlap
        Fraction of cell types present in each batch.

    Returns
    -------
    The simulated dataset.

    Examples
    --------
    >>> import pandas as pd
    >>> import metricscape as ms
    >>> data = ms.sim.simulate_dataset(
    ...     n_cells=1000,
    ...     n_batches=4,
    ...     n_cell_types=4,
    ...     batch_imbalance=0.4,
    ...     n_groups=2,
    ...     group_effect=5,
    ...     cell_type_overlap=0.5,
    ... )

    Imbalanced batches, each nested in one of two groups and holding half of the cell types:

    >>> pd.crosstab(data.obs["batch"], data.obs["cell_type"])
    cell_type  ct_0  ct_1  ct_2  ct_3
    batch
    batch_0     271   312     0     0
    batch_1       0   107   109     0
    batch_2       0     0    60    61
    batch_3      39     0     0    41
    >>> pd.crosstab(data.obs["batch"], data.obs["batch_group"])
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

    Returns
    -------
    Integrated cells x dims matrix.

    Examples
    --------
    >>> import numpy as np
    >>> import metricscape as ms
    >>> data = ms.sim.simulate_dataset(n_cells=500, n_groups=2, group_effect=5)
    >>> bool(np.allclose(ms.sim.integrate(data), data.X_true))
    True
    >>> bool(np.allclose(ms.sim.integrate(data, strength=0), data.X))
    True

    With ``nested_only``, the group (site) effect remains:

    >>> residual = ms.sim.integrate(data, nested_only=True) - data.X_true
    >>> group = data.obs["batch_group"].to_numpy()
    >>> round(float(residual[group == "group_0"].std(axis=0).max()), 3)
    0.0
    >>> bool(np.allclose(residual[group == "group_0"].mean(0), residual[group == "group_1"].mean(0)))
    False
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

    Parameters
    ----------
    X
        Cells x dims matrix (e.g. ``data.X_true``).
    labels
        Label per cell; cells are pulled to their label centroid.
    strength
        0 = unchanged, 1 = collapsed to centroids.

    Returns
    -------
    Overcorrected cells x dims matrix.

    Examples
    --------
    >>> import numpy as np
    >>> import metricscape as ms
    >>> data = ms.sim.simulate_dataset(n_cells=500, n_subtypes=3)
    >>> labels = data.obs["cell_type"].to_numpy()
    >>> emb = ms.sim.overcorrect(data.X_true, labels, strength=1)

    Every cell type collapses to a point, erasing its sub-types:

    >>> round(float(emb[labels == "ct_0"].std(axis=0).max()), 3)
    0.0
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
    X
        Cells x dims matrix.
    labels
        Label per cell.
    seed
        Random seed.

    Returns
    -------
    Cells x dims matrix with relocated labels.

    Examples
    --------
    >>> import numpy as np
    >>> import metricscape as ms
    >>> data = ms.sim.simulate_dataset(n_cells=500)
    >>> labels = data.obs["cell_type"].to_numpy()
    >>> emb = ms.sim.drift_islands(data.X_true, labels, seed=1)

    Within-cell-type structure is kept, the arrangement of cell types is not:

    >>> idx = labels == "ct_0"
    >>> bool(np.allclose(emb[idx] - emb[idx].mean(0), data.X_true[idx] - data.X_true[idx].mean(0)))
    True
    >>> bool(np.allclose(emb[idx].mean(0), data.X_true[idx].mean(0)))
    False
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
    """OpenProblems control methods as ``data -> embedding`` callables for :func:`~metricscape.sim.evaluate_space`.

    Parameters
    ----------
    batch_key, label_key
        Batch and cell-type columns of the simulated ``obs``.
    n_comps
        PCA components (capped at the number of simulated dimensions).

    Returns
    -------
    Mapping control id -> ``f(data) -> embedding``.

    Examples
    --------
    >>> import metricscape as ms
    >>> methods = ms.sim.control_methods()
    >>> sorted(methods)
    ['embed_cell_types', 'embed_cell_types_jittered', 'no_integration', 'no_integration_batch', 'shuffle_integration', 'shuffle_integration_by_batch', 'shuffle_integration_by_cell_type']
    >>> data = ms.sim.simulate_dataset(n_cells=200)
    >>> methods["embed_cell_types"](data).shape
    (200, 5)
    """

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
        (:func:`~metricscape.sim.integrate`), the unintegrated data and :func:`~metricscape.sim.control_methods`.
    simulate
        Dataset simulator taking the covariates and ``seed``.
    seed
        Base seed; point ``i`` uses ``seed + i``.

    Returns
    -------
    Long score table (see :data:`~metricscape.io.SCORE_COLUMNS`) merged with the covariates.

    Examples
    --------
    >>> import numpy as np
    >>> import metricscape as ms
    >>> def same_batch_neighbour(emb, obs):
    ...     # toy metric: fraction of cells whose nearest neighbour is from another batch
    ...     d = ((emb[:, None] - emb[None]) ** 2).sum(-1)
    ...     np.fill_diagonal(d, np.inf)
    ...     batch = obs["batch"].to_numpy()
    ...     return float((batch[d.argmin(1)] != batch).mean())
    >>> space = ms.sim.SearchSpace({"batch_effect": (0, 10)}).grid(3).assign(n_cells=200)
    >>> scores = ms.sim.evaluate_space(
    ...     space,
    ...     metrics={"mixing": same_batch_neighbour},
    ...     methods={"oracle": ms.sim.integrate, "unintegrated": lambda d: d.X},
    ... )
    >>> scores.round(2)[["dataset_id", "batch_effect", "method_id", "metric_value"]]
      dataset_id  batch_effect     method_id  metric_value
    0      sim_0           0.0        oracle          0.77
    1      sim_0           0.0  unintegrated          0.77
    2      sim_1           5.0        oracle          0.78
    3      sim_1           5.0  unintegrated          0.00
    4      sim_2          10.0        oracle          0.71
    5      sim_2          10.0  unintegrated          0.00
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

    Batch sizes are set to the power-law profile of :func:`~metricscape.sim.batch_sizes`, scaled to the
    largest size reachable without upsampling; batches keep their size rank.

    Parameters
    ----------
    batch
        Batch label per cell.
    imbalance
        Target Gini coefficient.
    seed
        Random seed.

    Returns
    -------
    Sorted indices of the cells to keep.

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> import metricscape as ms
    >>> batch = np.repeat(["a", "b", "c", "d"], [400, 300, 200, 100])
    >>> round(ms.pp.gini(pd.Series(batch).value_counts()), 2)
    0.25
    >>> keep = ms.sim.subsample_batches(batch, imbalance=0.5)
    >>> pd.Series(batch[keep]).value_counts()
    a    400
    b    107
    c     49
    d     28
    Name: count, dtype: int64
    >>> round(ms.pp.gini(pd.Series(batch[keep]).value_counts()), 2)
    0.5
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

    Parameters
    ----------
    n_cells
        Number of cells.
    n_batches
        Number of pseudo batches.
    imbalance
        Target Gini coefficient of pseudo-batch sizes.
    seed
        Random seed.

    Returns
    -------
    Randomly assigned pseudo-batch label per cell.

    Examples
    --------
    >>> import pandas as pd
    >>> import metricscape as ms
    >>> batch = ms.sim.pseudo_batches(1000, n_batches=3, imbalance=0.3)
    >>> pd.Series(batch).value_counts()
    pseudo_0    601
    pseudo_1    250
    pseudo_2    149
    Name: count, dtype: int64
    """
    sizes = batch_sizes(n_cells, n_batches, imbalance)
    labels = np.repeat([f"pseudo_{i}" for i in range(len(sizes))], sizes)
    return np.random.default_rng(seed).permutation(labels)


def restrict_cell_types(batch, labels, cell_type_overlap: float, seed: int | None = 0) -> np.ndarray:
    """Drop cell types from batches so each batch keeps a fraction of its cell types.

    Creates partial cell-type overlap between batches (the iLISI/kBET failure case) in a real
    dataset. Every cell type is kept in at least one batch.

    Parameters
    ----------
    batch
        Batch label per cell.
    labels
        Cell-type label per cell.
    cell_type_overlap
        Fraction of its cell types each batch keeps.
    seed
        Random seed.

    Returns
    -------
    Sorted indices of the cells to keep.

    Examples
    --------
    >>> import pandas as pd
    >>> import metricscape as ms
    >>> data = ms.sim.simulate_dataset(n_cells=1000, n_batches=3, n_cell_types=4)
    >>> keep = ms.sim.restrict_cell_types(data.obs["batch"], data.obs["cell_type"], cell_type_overlap=0.5)
    >>> obs = data.obs.iloc[keep]
    >>> pd.crosstab(obs["batch"], obs["cell_type"])
    cell_type  ct_0  ct_1  ct_2  ct_3
    batch
    batch_0       0    75    89     0
    batch_1      82    75     0     0
    batch_2      97     0     0    84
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
    """Map fine labels to coarser ones (unmapped labels are kept), to vary annotation granularity.

    Parameters
    ----------
    labels
        Label per cell.
    mapping
        Mapping fine label -> coarse label.

    Returns
    -------
    Coarse label per cell.

    Examples
    --------
    >>> import metricscape as ms
    >>> ms.sim.coarsen_labels(["CD4 T", "CD8 T", "B"], {"CD4 T": "T", "CD8 T": "T"})
    array(['T', 'T', 'B'], dtype=object)
    """
    return pd.Series(np.asarray(labels)).map(lambda x: mapping.get(x, x)).to_numpy()


def subset_by(obs: pd.DataFrame, key: str, min_cells: int = 0) -> dict[str, np.ndarray]:
    """Split a dataset into sub-datasets by a biological covariate (e.g. lineage, tissue).

    Augments a benchmark with more, smaller datasets that span a wider range of dataset
    properties.

    Parameters
    ----------
    obs
        Per-cell annotations.
    key
        Column to split by.
    min_cells
        Minimum cells per subset.

    Returns
    -------
    Mapping category -> indices of its cells, for categories with at least ``min_cells`` cells.

    Examples
    --------
    >>> import pandas as pd
    >>> import metricscape as ms
    >>> obs = pd.DataFrame({"tissue": ["lung"] * 5 + ["liver"] * 3 + ["skin"]})
    >>> ms.sim.subset_by(obs, "tissue", min_cells=2)
    {'lung': array([0, 1, 2, 3, 4]), 'liver': array([5, 6, 7])}
    """
    values = obs[key].to_numpy()
    out = {str(v): np.flatnonzero(values == v) for v in pd.unique(values)}
    return {k: v for k, v in out.items() if len(v) >= min_cells}
