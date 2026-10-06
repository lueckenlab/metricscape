"""Control methods of the OpenProblems batch-integration task.

Ports of the control methods in
`openproblems-bio/task_batch_integration <https://github.com/openproblems-bio/task_batch_integration>`_
(``src/control_methods``) for :class:`~anndata.AnnData` input. Like scanpy functions, they modify
``adata`` in place and store their output embedding in ``adata.obsm``:

- *positive* controls (:func:`~metricscape.controls.embed_cell_types`,
  :func:`~metricscape.controls.embed_cell_types_jittered`) embed cells by their label, i.e. an
  upper bound on label-based bio-conservation;
- *negative* controls (``shuffle_integration*``) permute cells, globally or within batches or
  cell types;
- *baseline* controls (:func:`~metricscape.controls.no_integration`,
  :func:`~metricscape.controls.no_integration_batch`) use a PCA of the unintegrated data,
  globally or per batch.

The feature matrix is never densified or copied. OpenProblems embeds the permuted features of the
negative controls with PCA; since PCA of row-permuted data equals the row-permuted PCA, the
shuffle controls permute the rows of the shared ``adata.obsm["X_pca"]`` instead (computed once with
:func:`scanpy.pp.pca` if missing). Permuted feature matrices, which keep the input's sparsity,
can still be stored as a layer via ``features_key``.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd
import scanpy as sc
from anndata import AnnData
from scipy import sparse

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
    Sparse input is not densified.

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
    >>> from scipy import sparse
    >>> import metricscape as ms
    >>> X = sparse.random(100, 20, density=0.2, format="csr", random_state=0)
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


def _ensure_pca(adata: AnnData, use_rep: str, layer: str | None, n_comps: int):
    """Return ``adata.obsm[use_rep]``, computing it with :func:`scanpy.pp.pca` if missing."""
    if use_rep not in adata.obsm:
        k = min(n_comps, min(adata.shape) - 1)
        sc.pp.pca(adata, n_comps=k, layer=layer, key_added=None if use_rep == "X_pca" else use_rep)
    return adata.obsm[use_rep]


def _permutation(n: int, partition=None, seed=None) -> np.ndarray:
    """Row order permuting cells within each partition (all cells if ``partition`` is None)."""
    rng = _rng(seed)
    order = np.arange(n)
    partition = np.zeros(n) if partition is None else np.asarray(partition)
    for p in pd.unique(partition):
        idx = np.flatnonzero(partition == p)
        order[idx] = rng.permutation(idx)
    return order


def _shuffle(adata, partition, use_rep, layer, n_comps, key_added, features_key, seed) -> None:
    order = _permutation(adata.n_obs, partition, seed)
    adata.obsm[key_added] = np.asarray(_ensure_pca(adata, use_rep, layer, n_comps))[order]
    if features_key is not None:
        adata.layers[features_key] = _features(adata, layer)[order]


def embed_cell_types(adata: AnnData, label_key: str = "cell_type", key_added: str = "X_embed_cell_types") -> None:
    """Positive control: one-hot encoding of cell-type labels.

    Parameters
    ----------
    adata
        Annotated data matrix; modified in place.
    label_key
        Cell-type column in ``adata.obs``.
    key_added
        The sparse (CSR) cells x cell types one-hot matrix, columns in sorted label order, is
        stored in ``adata.obsm[key_added]``.

    Examples
    --------
    >>> import anndata as ad
    >>> import numpy as np
    >>> import pandas as pd
    >>> from scipy import sparse
    >>> import metricscape as ms
    >>> adata = ad.AnnData(
    ...     X=sparse.random(300, 200, density=0.1, format="csr", random_state=0, dtype=np.float32),
    ...     obs=pd.DataFrame(
    ...         {"batch": np.repeat(["a", "b", "c"], 100), "cell_type": np.tile(["T", "B", "NK"], 100)},
    ...         index=[f"cell_{i}" for i in range(300)],
    ...     ),
    ... )
    >>> ms.controls.embed_cell_types(adata)
    >>> emb = adata.obsm["X_embed_cell_types"]
    >>> sparse.issparse(emb), emb.shape, emb.nnz
    (True, (300, 3), 300)
    >>> emb[:3].toarray()
    array([[0., 0., 1.],
           [1., 0., 0.],
           [0., 1., 0.]], dtype=float32)
    """
    codes, _ = pd.factorize(adata.obs[label_key].to_numpy(), sort=True)
    shape = (adata.n_obs, int(codes.max()) + 1)
    adata.obsm[key_added] = sparse.csr_matrix(
        (np.ones(adata.n_obs, dtype=np.float32), (np.arange(adata.n_obs), codes)), shape=shape
    )


def embed_cell_types_jittered(
    adata: AnnData,
    label_key: str = "cell_type",
    jitter: float = 0.01,
    key_added: str = "X_embed_cell_types_jittered",
    seed=None,
) -> None:
    """Positive control: :func:`~metricscape.controls.embed_cell_types` plus uniform noise in ``[-jitter, jitter]``.

    Parameters
    ----------
    adata
        Annotated data matrix; modified in place.
    label_key
        Cell-type column in ``adata.obs``.
    jitter
        Half-width of the uniform noise.
    key_added
        The cells x cell types matrix is stored in ``adata.obsm[key_added]``. It is dense, as the
        noise fills every entry (one column per cell type, so it stays small).
    seed
        Random seed or generator.

    Examples
    --------
    >>> import anndata as ad
    >>> import numpy as np
    >>> import pandas as pd
    >>> from scipy import sparse
    >>> import metricscape as ms
    >>> adata = ad.AnnData(
    ...     X=sparse.random(300, 200, density=0.1, format="csr", random_state=0, dtype=np.float32),
    ...     obs=pd.DataFrame(
    ...         {"batch": np.repeat(["a", "b", "c"], 100), "cell_type": np.tile(["T", "B", "NK"], 100)},
    ...         index=[f"cell_{i}" for i in range(300)],
    ...     ),
    ... )
    >>> ms.controls.embed_cell_types_jittered(adata, jitter=0.01, seed=0)
    >>> emb = adata.obsm["X_embed_cell_types_jittered"]
    >>> ms.controls.embed_cell_types(adata)
    >>> bool(np.abs(emb - adata.obsm["X_embed_cell_types"].toarray()).max() <= 0.01)
    True
    """
    codes, _ = pd.factorize(adata.obs[label_key].to_numpy(), sort=True)
    emb = _rng(seed).uniform(-jitter, jitter, (adata.n_obs, int(codes.max()) + 1)).astype(np.float32)
    emb[np.arange(adata.n_obs), codes] += 1
    adata.obsm[key_added] = emb


def shuffle_integration(
    adata: AnnData,
    use_rep: str = "X_pca",
    layer: str | None = None,
    n_comps: int = 50,
    key_added: str = "X_shuffle_integration",
    features_key: str | None = None,
    seed=None,
) -> None:
    """Negative control: randomly permute cells.

    Parameters
    ----------
    adata
        Annotated data matrix; modified in place.
    use_rep
        PCA embedding in ``adata.obsm`` to permute; computed from ``layer`` with
        :func:`scanpy.pp.pca` if missing.
    layer
        Layer holding the features (default: ``adata.X``; OpenProblems uses ``"normalized"``).
    n_comps
        Number of components if the PCA has to be computed.
    key_added
        The permuted embedding is stored in ``adata.obsm[key_added]``.
    features_key
        If given, also store the permuted feature matrix (sparse if the input is) in
        ``adata.layers[features_key]``, the output OpenProblems uses.
    seed
        Random seed or generator.

    Examples
    --------
    >>> import anndata as ad
    >>> import numpy as np
    >>> import pandas as pd
    >>> from scipy import sparse
    >>> import metricscape as ms
    >>> adata = ad.AnnData(
    ...     X=sparse.random(300, 200, density=0.1, format="csr", random_state=0, dtype=np.float32),
    ...     obs=pd.DataFrame(
    ...         {"batch": np.repeat(["a", "b", "c"], 100), "cell_type": np.tile(["T", "B", "NK"], 100)},
    ...         index=[f"cell_{i}" for i in range(300)],
    ...     ),
    ... )
    >>> ms.controls.shuffle_integration(adata, n_comps=10, seed=0)

    The PCA is computed once with :func:`scanpy.pp.pca`; the control permutes its rows and leaves ``X`` sparse:

    >>> sorted(k for k in adata.obsm)
    ['X_pca', 'X_shuffle_integration']
    >>> sparse.issparse(adata.X)
    True

    Store the permuted (still sparse) features as well, as OpenProblems does:

    >>> ms.controls.shuffle_integration(adata, features_key="shuffled", seed=0)
    >>> sparse.issparse(adata.layers["shuffled"])
    True
    """
    _shuffle(adata, None, use_rep, layer, n_comps, key_added, features_key, seed)


def shuffle_integration_by_batch(
    adata: AnnData,
    batch_key: str = "batch",
    use_rep: str = "X_pca",
    layer: str | None = None,
    n_comps: int = 50,
    key_added: str = "X_shuffle_integration_by_batch",
    features_key: str | None = None,
    seed=None,
) -> None:
    """Negative control: permute cells within each batch.

    Parameters
    ----------
    adata
        Annotated data matrix; modified in place.
    batch_key
        Batch column in ``adata.obs``.
    use_rep
        PCA embedding in ``adata.obsm`` to permute; computed if missing.
    layer
        Layer holding the features (default: ``adata.X``).
    n_comps
        Number of components if the PCA has to be computed.
    key_added
        The permuted embedding is stored in ``adata.obsm[key_added]``.
    features_key
        If given, also store the permuted feature matrix in ``adata.layers[features_key]``.
    seed
        Random seed or generator.

    Examples
    --------
    >>> import anndata as ad
    >>> import numpy as np
    >>> import pandas as pd
    >>> from scipy import sparse
    >>> import metricscape as ms
    >>> adata = ad.AnnData(
    ...     X=sparse.random(300, 200, density=0.1, format="csr", random_state=0, dtype=np.float32),
    ...     obs=pd.DataFrame(
    ...         {"batch": np.repeat(["a", "b", "c"], 100), "cell_type": np.tile(["T", "B", "NK"], 100)},
    ...         index=[f"cell_{i}" for i in range(300)],
    ...     ),
    ... )
    >>> ms.controls.shuffle_integration_by_batch(adata, n_comps=10, seed=0)

    Batch means of the embedding are unchanged because cells are only exchanged within a batch:

    >>> emb, pcs = adata.obsm["X_shuffle_integration_by_batch"], adata.obsm["X_pca"]
    >>> in_a = (adata.obs["batch"] == "a").to_numpy()
    >>> bool(np.allclose(emb[in_a].mean(0), pcs[in_a].mean(0), atol=1e-5))
    True
    """
    _shuffle(adata, adata.obs[batch_key].to_numpy(), use_rep, layer, n_comps, key_added, features_key, seed)


def shuffle_integration_by_cell_type(
    adata: AnnData,
    label_key: str = "cell_type",
    use_rep: str = "X_pca",
    layer: str | None = None,
    n_comps: int = 50,
    key_added: str = "X_shuffle_integration_by_cell_type",
    features_key: str | None = None,
    seed=None,
) -> None:
    """Negative control: permute cells within each cell type.

    Parameters
    ----------
    adata
        Annotated data matrix; modified in place.
    label_key
        Cell-type column in ``adata.obs``.
    use_rep
        PCA embedding in ``adata.obsm`` to permute; computed if missing.
    layer
        Layer holding the features (default: ``adata.X``).
    n_comps
        Number of components if the PCA has to be computed.
    key_added
        The permuted embedding is stored in ``adata.obsm[key_added]``.
    features_key
        If given, also store the permuted feature matrix in ``adata.layers[features_key]``.
    seed
        Random seed or generator.

    Examples
    --------
    >>> import anndata as ad
    >>> import numpy as np
    >>> import pandas as pd
    >>> from scipy import sparse
    >>> import metricscape as ms
    >>> adata = ad.AnnData(
    ...     X=sparse.random(300, 200, density=0.1, format="csr", random_state=0, dtype=np.float32),
    ...     obs=pd.DataFrame(
    ...         {"batch": np.repeat(["a", "b", "c"], 100), "cell_type": np.tile(["T", "B", "NK"], 100)},
    ...         index=[f"cell_{i}" for i in range(300)],
    ...     ),
    ... )
    >>> ms.controls.shuffle_integration_by_cell_type(adata, n_comps=10, seed=0)
    >>> emb, pcs = adata.obsm["X_shuffle_integration_by_cell_type"], adata.obsm["X_pca"]
    >>> is_t = (adata.obs["cell_type"] == "T").to_numpy()
    >>> bool(np.allclose(emb[is_t].mean(0), pcs[is_t].mean(0), atol=1e-5))
    True
    """
    _shuffle(adata, adata.obs[label_key].to_numpy(), use_rep, layer, n_comps, key_added, features_key, seed)


def no_integration(
    adata: AnnData,
    use_rep: str = "X_pca",
    layer: str | None = None,
    n_comps: int = 50,
    key_added: str = "X_no_integration",
) -> None:
    """Baseline control: PCA of the unintegrated data.

    Parameters
    ----------
    adata
        Annotated data matrix; modified in place.
    use_rep
        PCA embedding in ``adata.obsm`` (OpenProblems uses the precomputed ``"X_pca"``); computed
        from ``layer`` with :func:`scanpy.pp.pca` if missing.
    layer
        Layer holding the features (default: ``adata.X``).
    n_comps
        Number of components if the PCA has to be computed.
    key_added
        The embedding is stored in ``adata.obsm[key_added]``.

    Examples
    --------
    >>> import anndata as ad
    >>> import numpy as np
    >>> import pandas as pd
    >>> from scipy import sparse
    >>> import metricscape as ms
    >>> adata = ad.AnnData(
    ...     X=sparse.random(300, 200, density=0.1, format="csr", random_state=0, dtype=np.float32),
    ...     obs=pd.DataFrame(
    ...         {"batch": np.repeat(["a", "b", "c"], 100), "cell_type": np.tile(["T", "B", "NK"], 100)},
    ...         index=[f"cell_{i}" for i in range(300)],
    ...     ),
    ... )
    >>> ms.controls.no_integration(adata, n_comps=10)
    >>> adata.obsm["X_no_integration"].shape
    (300, 10)

    An existing PCA is reused:

    >>> bool(np.array_equal(adata.obsm["X_no_integration"], adata.obsm["X_pca"]))
    True
    """
    adata.obsm[key_added] = _ensure_pca(adata, use_rep, layer, n_comps)


def no_integration_batch(
    adata: AnnData,
    batch_key: str = "batch",
    layer: str | None = None,
    n_comps: int = 50,
    key_added: str = "X_no_integration_batch",
) -> None:
    """Baseline control: PCA computed independently per batch.

    Batches with ``n_comps`` or fewer cells get fewer components (zero-padded), as in OpenProblems.

    Parameters
    ----------
    adata
        Annotated data matrix; modified in place.
    batch_key
        Batch column in ``adata.obs``.
    layer
        Layer holding the features (default: ``adata.X``, sparse or dense).
    n_comps
        Number of principal components per batch.
    key_added
        The cells x ``n_comps`` embedding is stored in ``adata.obsm[key_added]``.

    Examples
    --------
    >>> import anndata as ad
    >>> import numpy as np
    >>> import pandas as pd
    >>> from scipy import sparse
    >>> import metricscape as ms
    >>> adata = ad.AnnData(
    ...     X=sparse.random(300, 200, density=0.1, format="csr", random_state=0, dtype=np.float32),
    ...     obs=pd.DataFrame(
    ...         {"batch": np.repeat(["a", "b", "c"], 100), "cell_type": np.tile(["T", "B", "NK"], 100)},
    ...         index=[f"cell_{i}" for i in range(300)],
    ...     ),
    ... )
    >>> ms.controls.no_integration_batch(adata, n_comps=10)
    >>> adata.obsm["X_no_integration_batch"].shape
    (300, 10)
    """
    X = _features(adata, layer)
    batch = adata.obs[batch_key].to_numpy()
    out = np.zeros((adata.n_obs, n_comps), dtype=np.float32)
    for b in pd.unique(batch):
        idx = np.flatnonzero(batch == b)
        out[idx] = pca(X[idx], n_comps)
    adata.obsm[key_added] = out


def run_controls(
    adata: AnnData,
    batch_key: str = "batch",
    label_key: str = "cell_type",
    layer: str | None = None,
    controls: list[str] | None = None,
    use_rep: str = "X_pca",
    n_comps: int = 50,
    key_prefix: str = "X_",
    seed=0,
) -> None:
    """Run OpenProblems control methods, storing their embeddings in ``adata.obsm``.

    The global PCA (``adata.obsm[use_rep]``) is computed at most once and shared by the baseline
    and shuffle controls.

    Parameters
    ----------
    adata
        Annotated data matrix with batch and cell-type annotations; modified in place.
    batch_key, label_key
        Batch and cell-type columns in ``adata.obs``.
    layer
        Layer holding the features (default: ``adata.X``).
    controls
        Control ids to run (default: all of :data:`~metricscape.controls.CONTROL_TYPES`).
    use_rep
        PCA embedding in ``adata.obsm``; computed with :func:`scanpy.pp.pca` if missing.
    n_comps
        Number of principal components.
    key_prefix
        Each embedding is stored as ``adata.obsm[key_prefix + control_id]``.
    seed
        Random seed for shuffling and jitter.

    Examples
    --------
    >>> import anndata as ad
    >>> import numpy as np
    >>> import pandas as pd
    >>> from scipy import sparse
    >>> import metricscape as ms
    >>> adata = ad.AnnData(
    ...     X=sparse.random(300, 200, density=0.1, format="csr", random_state=0, dtype=np.float32),
    ...     obs=pd.DataFrame(
    ...         {"batch": np.repeat(["a", "b", "c"], 100), "cell_type": np.tile(["T", "B", "NK"], 100)},
    ...         index=[f"cell_{i}" for i in range(300)],
    ...     ),
    ... )
    >>> ms.controls.run_controls(adata, n_comps=10)
    >>> list(adata.obsm)
    ['X_embed_cell_types', 'X_embed_cell_types_jittered', 'X_pca', 'X_shuffle_integration', 'X_shuffle_integration_by_batch', 'X_shuffle_integration_by_cell_type', 'X_no_integration', 'X_no_integration_batch']
    >>> sparse.issparse(adata.X)
    True
    """
    rng = _rng(seed)
    funcs: dict[str, Callable[[str], None]] = {
        "embed_cell_types": lambda k: embed_cell_types(adata, label_key, key_added=k),
        "embed_cell_types_jittered": lambda k: embed_cell_types_jittered(adata, label_key, key_added=k, seed=rng),
        "shuffle_integration": lambda k: shuffle_integration(adata, use_rep, layer, n_comps, key_added=k, seed=rng),
        "shuffle_integration_by_batch": lambda k: shuffle_integration_by_batch(
            adata, batch_key, use_rep, layer, n_comps, key_added=k, seed=rng
        ),
        "shuffle_integration_by_cell_type": lambda k: shuffle_integration_by_cell_type(
            adata, label_key, use_rep, layer, n_comps, key_added=k, seed=rng
        ),
        "no_integration": lambda k: no_integration(adata, use_rep, layer, n_comps, key_added=k),
        "no_integration_batch": lambda k: no_integration_batch(adata, batch_key, layer, n_comps, key_added=k),
    }
    for name in CONTROL_TYPES if controls is None else controls:
        funcs[name](key_prefix + name)
