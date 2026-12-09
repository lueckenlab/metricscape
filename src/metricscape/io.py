"""Reading benchmark scores into the canonical long-format table, and multimodal input data into AnnData."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

#: Columns every score table must contain.
SCORE_COLUMNS = ("dataset_id", "method_id", "metric_id", "metric_value")


def read_scores_yaml(
    path: str | Path,
    keep_methods: Iterable[str] | None = None,
    drop_metrics: Iterable[str] = (),
) -> pd.DataFrame:
    """Read an OpenProblems-style ``score_uns.yaml`` into a long score table.

    Each yaml entry holds one (dataset, method) run with parallel lists
    ``metric_ids`` and ``metric_values``; these are expanded to one row per metric.

    Parameters
    ----------
    path
        Path to the yaml file.
    keep_methods
        If given, only these methods (case-insensitive) are kept.
    drop_metrics
        Metric ids to drop.

    Returns
    -------
    Table with columns :data:`~metricscape.io.SCORE_COLUMNS`; missing values and the last path
    component of ``dataset_id`` are cleaned.

    Examples
    --------
    >>> import pathlib, tempfile
    >>> import metricscape as ms
    >>> path = pathlib.Path(tempfile.mkdtemp()) / "score_uns.yaml"
    >>> _ = path.write_text('''
    ... - dataset_id: openproblems/pancreas
    ...   method_id: scVI
    ...   metric_ids: [ari, ilisi]
    ...   metric_values: [0.81, 0.42]
    ... - dataset_id: openproblems/pancreas
    ...   method_id: PCA
    ...   metric_ids: [ari, ilisi]
    ...   metric_values: [0.65, null]
    ... ''')
    >>> ms.io.read_scores_yaml(path)
      dataset_id method_id metric_id  metric_value
    0   pancreas      scvi       ari          0.81
    1   pancreas      scvi     ilisi          0.42
    2   pancreas       pca       ari          0.65

    Keep only some methods:

    >>> ms.io.read_scores_yaml(path, keep_methods=["scVI"])
      dataset_id method_id metric_id  metric_value
    0   pancreas      scvi       ari          0.81
    1   pancreas      scvi     ilisi          0.42
    """
    with open(path) as f:
        data = yaml.safe_load(f) or []
    keep = None if keep_methods is None else {m.lower() for m in keep_methods}
    rows = []
    for entry in data:
        method = str(entry.get("method_id", "")).strip().lower()
        if keep is not None and method not in keep:
            continue
        for m_id, m_val in zip(entry.get("metric_ids", []), entry.get("metric_values", []), strict=False):
            rows.append(
                {
                    "dataset_id": entry.get("dataset_id"),
                    "method_id": method,
                    "metric_id": m_id,
                    "metric_value": m_val,
                }
            )
    return read_scores(pd.DataFrame(rows, columns=list(SCORE_COLUMNS)), drop_metrics=drop_metrics)


def read_scores(df: pd.DataFrame, drop_metrics: Iterable[str] = ()) -> pd.DataFrame:
    """Validate and clean a long-format score table.

    Parameters
    ----------
    df
        Table with at least the columns :data:`~metricscape.io.SCORE_COLUMNS`.
    drop_metrics
        Metric ids to remove.

    Returns
    -------
    A cleaned copy: NaN scores and ``drop_metrics`` removed, dataset ids reduced to their basename.

    Examples
    --------
    >>> import pandas as pd
    >>> import metricscape as ms
    >>> df = pd.DataFrame(
    ...     {
    ...         "dataset_id": ["openproblems/pancreas", "openproblems/lung", "openproblems/lung"],
    ...         "method_id": ["scvi", "scvi", "pca"],
    ...         "metric_id": ["ari", "kbet", "ari"],
    ...         "metric_value": [0.81, 0.3, None],
    ...     }
    ... )
    >>> ms.io.read_scores(df, drop_metrics=["kbet"])
      dataset_id method_id metric_id  metric_value
    0   pancreas      scvi       ari          0.81
    """
    missing = set(SCORE_COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    out = df.dropna(subset=["metric_value"]).copy()
    out = out[~out["metric_id"].isin(list(drop_metrics))]
    out["dataset_id"] = out["dataset_id"].astype(str).str.split("/").str[-1]
    return out.reset_index(drop=True)


def read_runs(
    paths: Iterable[str | Path],
    keep_methods: Iterable[str] | None = None,
    drop_metrics: Iterable[str] = (),
) -> pd.DataFrame:
    """Read several OpenProblems benchmark runs into one score table.

    Parameters
    ----------
    paths
        Run directories containing ``score_uns.yaml``, or the yaml files themselves.
    keep_methods, drop_metrics
        See :func:`~metricscape.io.read_scores_yaml`.

    Returns
    -------
    Score table with an additional ``run_id`` column (the run directory name). Compare
    completeness across runs with :func:`metricscape.tl.coverage` (``columns="run_id"``).

    Examples
    --------
    >>> import pathlib, tempfile
    >>> import metricscape as ms
    >>> root = pathlib.Path(tempfile.mkdtemp())
    >>> for run, metrics in [("run_1", "[ari, ilisi]"), ("run_2", "[ari]")]:
    ...     (root / run).mkdir()
    ...     _ = (root / run / "score_uns.yaml").write_text(
    ...         f"- {{dataset_id: op/pancreas, method_id: scvi, metric_ids: {metrics}, metric_values: [0.8, 0.4]}}"
    ...     )
    >>> scores = ms.io.read_runs([root / "run_1", root / "run_2"])
    >>> scores
      dataset_id method_id metric_id  metric_value run_id
    0   pancreas      scvi       ari           0.8  run_1
    1   pancreas      scvi     ilisi           0.4  run_1
    2   pancreas      scvi       ari           0.8  run_2

    ``ilisi`` is missing from the second run:

    >>> ms.tl.coverage(scores, columns="run_id")
    run_id     run_1  run_2
    metric_id
    ari            1      1
    ilisi          1      0
    """
    frames = []
    for path in paths:
        path = Path(path)
        file = path / "score_uns.yaml" if path.is_dir() else path
        df = read_scores_yaml(file, keep_methods=keep_methods, drop_metrics=drop_metrics)
        frames.append(df.assign(run_id=file.parent.name))
    return pd.concat(frames, ignore_index=True)


def read_citeseq(
    path: str | Path,
    batch_key: str = "batch",
    label_key: str = "cell_type",
    protein_key: str = "protein_counts",
    rna_mod: str = "rna",
    protein_mod: str = "prot",
):
    """Read paired RNA + protein (CITE-seq) data as one AnnData, the layout metricscape works on.

    Per-modality embeddings can then be computed into ``obsm`` (:func:`~metricscape.pp.rna_pca`,
    :func:`~metricscape.pp.adt_pca`, :func:`~metricscape.pp.joint_embedding`) and scored like any
    integration in :func:`~metricscape.sim.evaluate_datasets`.

    Parameters
    ----------
    path
        ``.h5ad`` file with RNA counts in ``X`` and protein counts in ``obsm[protein_key]``, or ``.h5mu``
        file with modalities ``rna_mod`` and ``protein_mod`` (cells present in both are kept).
    batch_key, label_key
        ``obs`` columns copied to ``obs["batch"]`` and ``obs["cell_type"]``.
    protein_key
        ``obsm`` key of the protein counts.
    rna_mod, protein_mod
        Modality names in an ``.h5mu`` file.

    Returns
    -------
    Annotated data matrix with RNA counts in ``X`` and ``layers["counts"]`` and protein counts in
    ``obsm[protein_key]``.
    """
    import anndata as ad

    path = Path(path)
    if path.suffix == ".h5mu":
        import mudata as md

        mdata: Any = md.read_h5mu(path)
        cells = mdata[rna_mod].obs_names.intersection(mdata[protein_mod].obs_names)
        adata = mdata[rna_mod][cells].copy()
        prot = mdata[protein_mod][cells]
        X = prot.X.toarray() if hasattr(prot.X, "toarray") else np.asarray(prot.X)
        adata.obsm[protein_key] = pd.DataFrame(X, index=cells, columns=prot.var_names)
        for k in (batch_key, label_key):
            if k not in adata.obs and k in mdata.obs:
                adata.obs[k] = mdata.obs.loc[cells, k].to_numpy()
    else:
        adata = ad.read_h5ad(path)
    adata.obs["batch"] = pd.Categorical(adata.obs[batch_key].astype(str))
    adata.obs["cell_type"] = pd.Categorical(adata.obs[label_key].astype(str))
    adata.layers["counts"] = adata.X.copy()
    return adata
