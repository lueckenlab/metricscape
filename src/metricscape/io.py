"""Reading benchmark scores into the canonical long-format table."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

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


def read_anndata(file: str | Path, **kwargs):
    """Read an AnnData file, preferring the scAtlasTb reader when it is installed.

    :func:`scatlastb_utils.io.read_anndata` handles zarr and h5ad, supports partial reads via
    ``select_keys`` and dask-backed slots via ``dask=True``, which matters when only ``obs`` and a
    neighbour graph are needed from an atlas-scale store. Without that package this falls back to
    :func:`anndata.io.read_zarr` or :func:`anndata.io.read_h5ad`, which read everything.

    Parameters
    ----------
    file
        Path to a ``.zarr`` or ``.h5ad`` store.
    **kwargs
        Forwarded to the underlying reader. Only passed on when ``scatlastb_utils`` is available, since
        the fallback readers do not accept them.

    Returns
    -------
    The loaded :class:`~anndata.AnnData`.
    """
    try:
        from scatlastb_utils.io import read_anndata as _read
    except ImportError:
        import anndata as ad

        path = Path(file)
        if kwargs:
            raise ImportError(
                f"Reader options {sorted(kwargs)} need scatlastb-utils; install it or drop the options."
            ) from None
        return ad.io.read_zarr(path) if path.suffix == ".zarr" else ad.io.read_h5ad(path)
    return _read(str(file), **kwargs)
