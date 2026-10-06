"""Control methods of the OpenProblems batch-integration task.

Ports of the control methods in
`openproblems-bio/task_batch_integration <https://github.com/openproblems-bio/task_batch_integration>`_
(``src/control_methods``) for :class:`~anndata.AnnData` input, so the same reference points can be
computed on simulated or perturbed data. Each control returns the integration output it represents:

- *positive* controls (:func:`~metricscape.controls.embed_cell_types`,
  :func:`~metricscape.controls.embed_cell_types_jittered`) return a perfect label embedding, i.e. an
  upper bound on label-based bio-conservation;
- *negative* controls (``shuffle_integration*``) return permuted *features*, which OpenProblems
  turns into an embedding with PCA before computing metrics;
- *baseline* controls (:func:`~metricscape.controls.no_integration`,
  :func:`~metricscape.controls.no_integration_batch`) return a PCA of the unintegrated data,
  globally or per batch.

:func:`~metricscape.controls.run_controls` runs all of them and stores the embeddings in ``adata.obsm``.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd
import scanpy as sc
from anndata import AnnData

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


def _features(adata: AnnData, layer: str | None):
    return adata.X if layer is None else adata.layers[layer]


def pca(X, n_comps: int = 50) -> np.ndarray:
    """Principal components of a dense or sparse matrix via :func:`scanpy.pp.pca`.

    Unlike :func:`scanpy.pp.pca`, inputs smaller than ``n_comps`` are allowed: OpenProblems'
    per-batch baseline needs an embedding of fixed width even for batches with few cells.

    Parameters
    ----------
    X
        Cells x features matrix.
    n_comps
        Number of components; at most ``min(X.shape) - 1`` are computed.

    Returns
    -------
    Cells x ``n_comps`` scores, zero-padded if fewer components exist.

    Examples
    --------
    >>> import numpy as np
    >>> import metricscape as ms
    >>> X = np.random.default_rng(0).normal(size=(100, 20))
    >>> ms.controls.pca(X, n_comps=5).shape
    (100, 5)

    Fewer components than requested are zero-padded:

    >>> emb = ms.controls.pca(X[:3], n_comps=5)
    >>> bool((emb[:, 2:] == 0).all())
    True
    """
    out = np.zeros((X.shape[0], n_comps), dtype=np.float32)
    k = min(n_comps, min(X.shape) - 1)
    if k >= 1:
        out[:, :k] = sc.pp.pca(X, n_comps=k)
    return out


def _randomize_features(X, partition=None, seed=None):
    """Permute rows of ``X`` within each partition (all rows if ``partition`` is None)."""
    rng = _rng(seed)
    order = np.arange(X.shape[0])
    partition = np.zeros(X.shape[0]) if partition is None else np.asarray(partition)
    for p in pd.unique(partition):
        idx = np.flatnonzero(partition == p)
        order[idx] = rng.permutation(idx)
    return X[order]


def embed_cell_types(adata: AnnData, label_key: str = "cell_type") -> np.ndarray:
    """Positive control: one-hot encoding of cell-type labels.

    Parameters
    ----------
    adata
        Annotated data matrix.
    label_key
        Cell-type column in ``adata.obs``.

    Returns
    -------
    Cells x cell types one-hot matrix (columns in sorted label order).

    Examples
    --------
    >>> import metricscape as ms
    >>> adata = ms.sim.simulate_dataset(n_cells=300, n_cell_types=4, n_dims=10)
    >>> emb = ms.controls.embed_cell_types(adata)
    >>> emb.shape
    (300, 4)
    >>> emb[:3]
    array([[1., 0., 0., 0.],
           [0., 0., 1., 0.],
           [0., 1., 0., 0.]])
    """
    codes, _ = pd.factorize(adata.obs[label_key].to_numpy(), sort=True)
    return np.eye(int(codes.max()) + 1)[codes]


def embed_cell_types_jittered(
    adata: AnnData, label_key: str = "cell_type", jitter: float = 0.01, seed=None
) -> np.ndarray:
    """Positive control: :func:`~metricscape.controls.embed_cell_types` plus uniform noise in ``[-jitter, jitter]``.

    Parameters
    ----------
    adata
        Annotated data matrix.
    label_key
        Cell-type column in ``adata.obs``.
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
    >>> adata = ms.sim.simulate_dataset(n_cells=300, n_cell_types=4, n_dims=10)
    >>> emb = ms.controls.embed_cell_types_jittered(adata, jitter=0.01, seed=0)
    >>> bool(np.abs(emb - ms.controls.embed_cell_types(adata)).max() <= 0.01)
    True
    """
    emb = embed_cell_types(adata, label_key)
    return emb + _rng(seed).uniform(-jitter, jitter, emb.shape)


def shuffle_integration(adata: AnnData, layer: str | None = None, seed=None):
    """Negative control: randomly permute cells' feature vectors.

    Parameters
    ----------
    adata
        Annotated data matrix.
    layer
        Layer holding the features (default: ``adata.X``; OpenProblems uses ``"normalized"``).
    seed
        Random seed or generator.

    Returns
    -------
    The feature matrix with rows permuted (dense or sparse, like the input).

    Examples
    --------
    >>> import numpy as np
    >>> import metricscape as ms
    >>> adata = ms.sim.simulate_dataset(n_cells=300, n_cell_types=4, n_dims=10)
    >>> X = ms.controls.shuffle_integration(adata, seed=0)

    The same feature vectors, assigned to different cells:

    >>> bool(np.allclose(np.sort(X, axis=0), np.sort(adata.X, axis=0)))
    True
    >>> bool(np.allclose(X, adata.X))
    False
    """
    return _randomize_features(_features(adata, layer), seed=seed)


def shuffle_integration_by_batch(adata: AnnData, batch_key: str = "batch", layer: str | None = None, seed=None):
    """Negative control: permute cells' feature vectors within each batch.

    Parameters
    ----------
    adata
        Annotated data matrix.
    batch_key
        Batch column in ``adata.obs``.
    layer
        Layer holding the features (default: ``adata.X``).
    seed
        Random seed or generator.

    Returns
    -------
    The feature matrix with rows permuted within batches.

    Examples
    --------
    >>> import numpy as np
    >>> import metricscape as ms
    >>> adata = ms.sim.simulate_dataset(n_cells=300, n_cell_types=4, n_dims=10)
    >>> X = ms.controls.shuffle_integration_by_batch(adata, seed=0)

    Batch means are unchanged because cells are only exchanged within a batch:

    >>> batch = adata.obs["batch"].to_numpy()
    >>> bool(np.allclose(X[batch == "batch_0"].mean(0), adata.X[batch == "batch_0"].mean(0)))
    True
    """
    return _randomize_features(_features(adata, layer), partition=adata.obs[batch_key].to_numpy(), seed=seed)


def shuffle_integration_by_cell_type(adata: AnnData, label_key: str = "cell_type", layer: str | None = None, seed=None):
    """Negative control: permute cells' feature vectors within each cell type.

    Parameters
    ----------
    adata
        Annotated data matrix.
    label_key
        Cell-type column in ``adata.obs``.
    layer
        Layer holding the features (default: ``adata.X``).
    seed
        Random seed or generator.

    Returns
    -------
    The feature matrix with rows permuted within cell types.

    Examples
    --------
    >>> import numpy as np
    >>> import metricscape as ms
    >>> adata = ms.sim.simulate_dataset(n_cells=300, n_cell_types=4, n_dims=10)
    >>> X = ms.controls.shuffle_integration_by_cell_type(adata, seed=0)
    >>> ct = adata.obs["cell_type"].to_numpy()
    >>> bool(np.allclose(X[ct == "ct_0"].mean(0), adata.X[ct == "ct_0"].mean(0)))
    True
    """
    return _randomize_features(_features(adata, layer), partition=adata.obs[label_key].to_numpy(), seed=seed)


def no_integration(
    adata: AnnData, layer: str | None = None, n_comps: int = 50, use_rep: str | None = None
) -> np.ndarray:
    """Baseline control: PCA of the unintegrated data.

    Parameters
    ----------
    adata
        Annotated data matrix.
    layer
        Layer holding the features (default: ``adata.X``).
    n_comps
        Number of principal components.
    use_rep
        Existing embedding in ``adata.obsm`` to return instead (OpenProblems uses the
        precomputed ``"X_pca"``).

    Returns
    -------
    Cells x ``n_comps`` PCA embedding.

    Examples
    --------
    >>> import metricscape as ms
    >>> adata = ms.sim.simulate_dataset(n_cells=300, n_cell_types=4, n_dims=10)
    >>> ms.controls.no_integration(adata, n_comps=5).shape
    (300, 5)
    """
    if use_rep is not None:
        return np.asarray(adata.obsm[use_rep])
    return pca(_features(adata, layer), n_comps)


def no_integration_batch(
    adata: AnnData, batch_key: str = "batch", layer: str | None = None, n_comps: int = 50
) -> np.ndarray:
    """Baseline control: PCA computed independently per batch.

    Batches with ``n_comps`` or fewer cells get fewer components (zero-padded), as in OpenProblems.

    Parameters
    ----------
    adata
        Annotated data matrix.
    batch_key
        Batch column in ``adata.obs``.
    layer
        Layer holding the features (default: ``adata.X``).
    n_comps
        Number of principal components per batch.

    Returns
    -------
    Cells x ``n_comps`` embedding, each batch in its own PCA space.

    Examples
    --------
    >>> import numpy as np
    >>> import metricscape as ms
    >>> adata = ms.sim.simulate_dataset(n_cells=200, n_batches=3, batch_imbalance=0.6, n_dims=10)
    >>> adata.obs["batch"].value_counts().sort_index()
    batch
    batch_0    184
    batch_1     13
    batch_2      3
    Name: count, dtype: int64
    >>> emb = ms.controls.no_integration_batch(adata, n_comps=5)
    >>> emb.shape
    (200, 5)
    """
    X = _features(adata, layer)
    batch = adata.obs[batch_key].to_numpy()
    out = np.zeros((adata.n_obs, n_comps), dtype=np.float32)
    for b in pd.unique(batch):
        idx = np.flatnonzero(batch == b)
        out[idx] = pca(X[idx], n_comps)
    return out


def run_controls(
    adata: AnnData,
    batch_key: str = "batch",
    label_key: str = "cell_type",
    layer: str | None = None,
    controls: list[str] | None = None,
    n_comps: int = 50,
    key_prefix: str = "X_",
    seed=0,
) -> None:
    """Run OpenProblems control methods and store their embeddings in ``adata.obsm``.

    Feature outputs of the negative controls are embedded with PCA, as OpenProblems does before
    computing embedding-based metrics.

    Parameters
    ----------
    adata
        Annotated data matrix with batch and cell-type annotations.
    batch_key, label_key
        Batch and cell-type columns in ``adata.obs``.
    layer
        Layer holding the features (default: ``adata.X``).
    controls
        Control ids to run (default: all of :data:`~metricscape.controls.CONTROL_TYPES`).
    n_comps
        PCA components for baselines and embedded feature outputs.
    key_prefix
        Each embedding is stored as ``adata.obsm[key_prefix + control_id]``.
    seed
        Random seed for shuffling and jitter.

    Examples
    --------
    >>> import metricscape as ms
    >>> adata = ms.sim.simulate_dataset(n_cells=300, n_cell_types=4, n_dims=10)
    >>> ms.controls.run_controls(adata, n_comps=5)
    >>> list(adata.obsm)
    ['X_true', 'batch_shift', 'X_embed_cell_types', 'X_embed_cell_types_jittered', 'X_shuffle_integration', 'X_shuffle_integration_by_batch', 'X_shuffle_integration_by_cell_type', 'X_no_integration', 'X_no_integration_batch']
    """
    rng = _rng(seed)
    funcs: dict[str, Callable[[], np.ndarray]] = {
        "embed_cell_types": lambda: embed_cell_types(adata, label_key),
        "embed_cell_types_jittered": lambda: embed_cell_types_jittered(adata, label_key, seed=rng),
        "shuffle_integration": lambda: pca(shuffle_integration(adata, layer, seed=rng), n_comps),
        "shuffle_integration_by_batch": lambda: pca(
            shuffle_integration_by_batch(adata, batch_key, layer, seed=rng), n_comps
        ),
        "shuffle_integration_by_cell_type": lambda: pca(
            shuffle_integration_by_cell_type(adata, label_key, layer, seed=rng), n_comps
        ),
        "no_integration": lambda: no_integration(adata, layer, n_comps),
        "no_integration_batch": lambda: no_integration_batch(adata, batch_key, layer, n_comps),
    }
    for name in CONTROL_TYPES if controls is None else controls:
        adata.obsm[key_prefix + name] = funcs[name]()
