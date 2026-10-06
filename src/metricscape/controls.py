"""Control methods of the OpenProblems batch-integration task.

NumPy ports of the control methods in
`openproblems-bio/task_batch_integration <https://github.com/openproblems-bio/task_batch_integration>`_
(``src/control_methods``), so the same reference points can be computed on simulated or
perturbed data. Each control returns the integration output it represents:

- *positive* controls (:func:`embed_cell_types`, :func:`embed_cell_types_jittered`) return a
  perfect label embedding, i.e. an upper bound on label-based bio-conservation;
- *negative* controls (``shuffle_integration*``) return permuted *features*, which OpenProblems
  turns into an embedding with PCA before computing metrics;
- *baseline* controls (:func:`no_integration`, :func:`no_integration_batch`) return a PCA of the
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
    Cells x ``n_comps`` scores, zero-padded if fewer components exist.
    """
    X = np.asarray(X, dtype=float)
    k = max(1, min(n_comps, min(X.shape) - 1))
    Xc = X - X.mean(axis=0)
    U, s, _ = np.linalg.svd(Xc, full_matrices=False)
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
    """
    codes, _ = pd.factorize(np.asarray(labels), sort=True)
    return np.eye(int(codes.max()) + 1)[codes]


def embed_cell_types_jittered(labels, jitter: float = 0.01, seed=None) -> np.ndarray:
    """Positive control: :func:`embed_cell_types` plus uniform noise in ``[-jitter, jitter]``."""
    emb = embed_cell_types(labels)
    return emb + _rng(seed).uniform(-jitter, jitter, emb.shape)


def shuffle_integration(X: np.ndarray, seed=None) -> np.ndarray:
    """Negative control: randomly permute cells' feature vectors."""
    return _randomize_features(X, seed=seed)


def shuffle_integration_by_batch(X: np.ndarray, batch, seed=None) -> np.ndarray:
    """Negative control: permute cells' feature vectors within each batch."""
    return _randomize_features(X, partition=batch, seed=seed)


def shuffle_integration_by_cell_type(X: np.ndarray, labels, seed=None) -> np.ndarray:
    """Negative control: permute cells' feature vectors within each cell type."""
    return _randomize_features(X, partition=labels, seed=seed)


def no_integration(X: np.ndarray, n_comps: int = 50) -> np.ndarray:
    """Baseline control: PCA of the unintegrated data."""
    return pca(X, n_comps)


def no_integration_batch(X: np.ndarray, batch, n_comps: int = 50) -> np.ndarray:
    """Baseline control: PCA computed independently per batch.

    Batches with ``n_comps`` or fewer cells get ``n_cells - 1`` components, as in OpenProblems.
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
        Control ids to run (default: all of :data:`CONTROL_TYPES`).
    embed
        Apply PCA to feature outputs of the negative controls, as OpenProblems does before
        computing embedding-based metrics.
    n_comps
        PCA components for baselines and embedded feature outputs.
    seed
        Random seed for shuffling and jitter.

    Returns
    -------
    Mapping control id -> cells x dims output.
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
