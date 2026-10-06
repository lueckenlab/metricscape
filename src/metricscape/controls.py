"""Control methods of the OpenProblems batch-integration task.

NumPy ports of the control methods in
`openproblems-bio/task_batch_integration <https://github.com/openproblems-bio/task_batch_integration>`_
(``src/control_methods``), so the same reference points can be computed on simulated or
perturbed data. Each control returns the integration output it represents:

- *positive* controls (:func:`~metricscape.controls.embed_cell_types`, :func:`~metricscape.controls.embed_cell_types_jittered`) return a
  perfect label embedding, i.e. an upper bound on label-based bio-conservation;
- *negative* controls (``shuffle_integration*``) return permuted *features*, which OpenProblems
  turns into an embedding with PCA before computing metrics;
- *baseline* controls (:func:`~metricscape.controls.no_integration`, :func:`~metricscape.controls.no_integration_batch`) return a PCA of the
  unintegrated data, globally or per batch.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd

#: Roles of the control methods, keyed by OpenProblems method id.
CONTROL_TYPES: dict[str, str] = {
    "embed_cell_types": "positive",
    "embed_cell_types_jittered": "positive",
    "shuffle_integration": "negative",
    "shuffle_integration_by_batch": "negative",
    "shuffle_integration_by_cell_type": "negative",
    "no_integration": "baseline",
    "no_integration_batch": "baseline",
}


def _rng(seed: int | np.random.Generator | None) -> np.random.Generator:
    return seed if isinstance(seed, np.random.Generator) else np.random.default_rng(seed)


def pca(X: np.ndarray, n_comps: int = 50) -> np.ndarray:
    """Principal component scores of ``X`` (centred, via SVD).

    Parameters
    ----------
    X
        Cells x features matrix.
    n_comps
        Number of components; capped at ``min(X.shape) - 1`` (at least 1).

    Returns
    -------
    Cells x ``n_comps`` scores, zero-padded if fewer components exist. Signs are fixed so the
    largest absolute loading of each component is positive.

    Examples
    --------
    >>> import numpy as np
    >>> import metricscape as ms
    >>> X = np.random.default_rng(0).normal(size=(100, 20))
    >>> ms.controls.pca(X, n_comps=5).shape
    (100, 5)

    Fewer components than requested are zero-padded:

    >>> ms.controls.pca(X[:3], n_comps=5).round(2)
    array([[-1.61,  2.63,  0.  ,  0.  ,  0.  ],
           [-2.22, -2.37,  0.  ,  0.  ,  0.  ],
           [ 3.83, -0.27,  0.  ,  0.  ,  0.  ]])
    """
    X = np.asarray(X, dtype=float)
    k = max(1, min(n_comps, min(X.shape) - 1))
    Xc = X - X.mean(axis=0)
    U, s, _ = np.linalg.svd(Xc, full_matrices=False)
    U = U * np.sign(U[np.abs(U).argmax(axis=0), np.arange(U.shape[1])])  # deterministic signs
    out = np.zeros((X.shape[0], n_comps))
    out[:, :k] = U[:, :k] * s[:k]
    return out


def _randomize_features(X: np.ndarray, partition=None, seed=None) -> np.ndarray:
    """Permute rows of ``X`` within each partition (all rows if ``partition`` is None)."""
    rng = _rng(seed)
    X = np.asarray(X)
    out = X.copy()
    partition = np.zeros(X.shape[0]) if partition is None else np.asarray(partition)
    for p in pd.unique(partition):
        idx = np.flatnonzero(partition == p)
        out[idx] = X[rng.permutation(idx)]
    return out


def embed_cell_types(labels) -> np.ndarray:
    """Positive control: one-hot encoding of cell-type labels.

    Parameters
    ----------
    labels
        Cell-type label per cell.

    Returns
    -------
    Cells x cell types one-hot matrix (columns in sorted label order).

    Examples
    --------
    >>> import metricscape as ms
    >>> ms.controls.embed_cell_types(["T cell", "B cell", "T cell"])
    array([[0., 1.],
           [1., 0.],
           [0., 1.]])
    """
    codes, _ = pd.factorize(np.asarray(labels), sort=True)
    return np.eye(int(codes.max()) + 1)[codes]


def embed_cell_types_jittered(labels, jitter: float = 0.01, seed=None) -> np.ndarray:
    """Positive control: :func:`~metricscape.controls.embed_cell_types` plus uniform noise in ``[-jitter, jitter]``.

    Parameters
    ----------
    labels
        Cell-type label per cell.
    jitter
        Half-width of the uniform noise.
    seed
        Random seed or generator.

    Returns
    -------
    Cells x cell types matrix.

    Examples
    --------
    >>> import numpy as np
    >>> import metricscape as ms
    >>> emb = ms.controls.embed_cell_types_jittered(["T cell", "B cell", "T cell"], jitter=0.01, seed=0)
    >>> emb.round(3)
    array([[ 0.003,  0.995],
           [ 0.991, -0.01 ],
           [ 0.006,  1.008]])
    >>> bool(np.abs(emb - ms.controls.embed_cell_types(["T cell", "B cell", "T cell"])).max() <= 0.01)
    True
    """
    emb = embed_cell_types(labels)
    return emb + _rng(seed).uniform(-jitter, jitter, emb.shape)


def shuffle_integration(X: np.ndarray, seed=None) -> np.ndarray:
    """Negative control: randomly permute cells' feature vectors.

    Parameters
    ----------
    X
        Cells x features matrix.
    seed
        Random seed or generator.

    Returns
    -------
    ``X`` with rows permuted.

    Examples
    --------
    >>> import numpy as np
    >>> import metricscape as ms
    >>> X = np.arange(8).reshape(4, 2)
    >>> ms.controls.shuffle_integration(X, seed=0)
    array([[4, 5],
           [0, 1],
           [2, 3],
           [6, 7]])
    """
    return _randomize_features(X, seed=seed)


def shuffle_integration_by_batch(X: np.ndarray, batch, seed=None) -> np.ndarray:
    """Negative control: permute cells' feature vectors within each batch.

    Parameters
    ----------
    X
        Cells x features matrix.
    batch
        Batch label per cell.
    seed
        Random seed or generator.

    Returns
    -------
    ``X`` with rows permuted within batches.

    Examples
    --------
    >>> import numpy as np
    >>> import metricscape as ms
    >>> X = np.arange(8).reshape(4, 2)

    Rows are only exchanged within a batch:

    >>> ms.controls.shuffle_integration_by_batch(X, batch=["a", "a", "b", "b"], seed=1)
    array([[0, 1],
           [2, 3],
           [4, 5],
           [6, 7]])
    """
    return _randomize_features(X, partition=batch, seed=seed)


def shuffle_integration_by_cell_type(X: np.ndarray, labels, seed=None) -> np.ndarray:
    """Negative control: permute cells' feature vectors within each cell type.

    Parameters
    ----------
    X
        Cells x features matrix.
    labels
        Cell-type label per cell.
    seed
        Random seed or generator.

    Returns
    -------
    ``X`` with rows permuted within cell types.

    Examples
    --------
    >>> import numpy as np
    >>> import metricscape as ms
    >>> X = np.arange(8).reshape(4, 2)
    >>> ms.controls.shuffle_integration_by_cell_type(X, labels=["T", "B", "T", "B"], seed=1)
    array([[0, 1],
           [2, 3],
           [4, 5],
           [6, 7]])
    """
    return _randomize_features(X, partition=labels, seed=seed)


def no_integration(X: np.ndarray, n_comps: int = 50) -> np.ndarray:
    """Baseline control: PCA of the unintegrated data.

    Parameters
    ----------
    X
        Cells x features matrix.
    n_comps
        Number of principal components.

    Returns
    -------
    Cells x ``n_comps`` PCA embedding.

    Examples
    --------
    >>> import metricscape as ms
    >>> data = ms.sim.simulate_dataset(n_cells=200, n_dims=10)
    >>> ms.controls.no_integration(data.X, n_comps=5).shape
    (200, 5)
    """
    return pca(X, n_comps)


def no_integration_batch(X: np.ndarray, batch, n_comps: int = 50) -> np.ndarray:
    """Baseline control: PCA computed independently per batch.

    Batches with ``n_comps`` or fewer cells get ``n_cells - 1`` components, as in OpenProblems.

    Parameters
    ----------
    X
        Cells x features matrix.
    batch
        Batch label per cell.
    n_comps
        Number of principal components per batch.

    Returns
    -------
    Cells x ``n_comps`` embedding, each batch in its own PCA space.

    Examples
    --------
    >>> import numpy as np
    >>> import metricscape as ms
    >>> X = np.random.default_rng(0).normal(size=(30, 8))
    >>> batch = np.array([0] * 26 + [1] * 4)
    >>> emb = ms.controls.no_integration_batch(X, batch, n_comps=5)
    >>> emb.shape
    (30, 5)

    The 4-cell batch only has 3 components; the rest are zero:

    >>> emb[batch == 1].round(2)
    array([[-1.68, -1.22,  1.34,  0.  ,  0.  ],
           [-2.62,  1.67, -0.61,  0.  ,  0.  ],
           [ 0.92, -1.58, -1.28,  0.  ,  0.  ],
           [ 3.38,  1.12,  0.55,  0.  ,  0.  ]])
    """
    X = np.asarray(X, dtype=float)
    batch = np.asarray(batch)
    out = np.zeros((X.shape[0], n_comps))
    for b in pd.unique(batch):
        idx = np.flatnonzero(batch == b)
        out[idx] = pca(X[idx], n_comps)
    return out


def run_controls(
    X: np.ndarray,
    obs: pd.DataFrame,
    batch_key: str = "batch",
    label_key: str = "cell_type",
    controls: list[str] | None = None,
    embed: bool = True,
    n_comps: int = 50,
    seed=0,
) -> dict[str, np.ndarray]:
    """Run OpenProblems control methods on one dataset.

    Parameters
    ----------
    X
        Cells x features matrix (e.g. normalised expression or a simulated latent space).
    obs
        Per-cell annotations holding ``batch_key`` and ``label_key``.
    controls
        Control ids to run (default: all of :data:`~metricscape.controls.CONTROL_TYPES`).
    embed
        Apply PCA to feature outputs of the negative controls, as OpenProblems does before
        computing embedding-based metrics.
    n_comps
        PCA components for baselines and embedded feature outputs.
    seed
        Random seed for shuffling and jitter.
    batch_key, label_key
        Batch and cell-type columns of ``obs``.

    Returns
    -------
    Mapping control id -> cells x dims output.

    Examples
    --------
    >>> import metricscape as ms
    >>> data = ms.sim.simulate_dataset(n_cells=300, n_cell_types=4, n_dims=10)
    >>> out = ms.controls.run_controls(data.X, data.obs, n_comps=5)
    >>> for name, emb in out.items():
    ...     print(name, emb.shape)
    embed_cell_types (300, 4)
    embed_cell_types_jittered (300, 4)
    shuffle_integration (300, 5)
    shuffle_integration_by_batch (300, 5)
    shuffle_integration_by_cell_type (300, 5)
    no_integration (300, 5)
    no_integration_batch (300, 5)
    """
    rng = _rng(seed)
    batch, labels = obs[batch_key].to_numpy(), obs[label_key].to_numpy()
    funcs: dict[str, Callable[[], np.ndarray]] = {
        "embed_cell_types": lambda: embed_cell_types(labels),
        "embed_cell_types_jittered": lambda: embed_cell_types_jittered(labels, seed=rng),
        "shuffle_integration": lambda: shuffle_integration(X, seed=rng),
        "shuffle_integration_by_batch": lambda: shuffle_integration_by_batch(X, batch, seed=rng),
        "shuffle_integration_by_cell_type": lambda: shuffle_integration_by_cell_type(X, labels, seed=rng),
        "no_integration": lambda: no_integration(X, n_comps),
        "no_integration_batch": lambda: no_integration_batch(X, batch, n_comps),
    }
    out = {}
    for name in CONTROL_TYPES if controls is None else controls:
        res = funcs[name]()
        if embed and name.startswith("shuffle"):
            res = pca(res, n_comps)
        out[name] = res
    return out
