"""Reading benchmark scores into the canonical long-format table."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from os import PathLike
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


_BOOLEAN = {"yes": 1, "no": 0, "true": 1, "false": 0, "y": 1, "n": 0}


def read_dataset_features(
    path: str | PathLike,
    rename: Mapping[str, str] | None = None,
    id_column: str = "dataset_id",
) -> pd.DataFrame:
    r"""Read user-provided dataset features from a TSV (or CSV) file.

    Use it for properties that cannot be computed from the data (e.g. annotation quality,
    sequencing protocol) or to override computed ones, then combine both with
    :func:`~metricscape.pp.merge_dataset_features`.

    Parameters
    ----------
    path
        Tab-separated file (comma-separated if the suffix is ``.csv``) with one row per dataset.
    rename
        Mapping of file column names to feature names, e.g. ``{"size": "n_cells"}``.
    id_column
        Column holding the dataset id; renamed to ``dataset_id``.

    Returns
    -------
    Feature table with a ``dataset_id`` column. As in :func:`~metricscape.io.read_scores`, dataset ids
    are reduced to their last path component, and yes/no or true/false columns become 1/0.

    Examples
    --------
    >>> import pathlib, tempfile
    >>> import metricscape as ms
    >>> path = pathlib.Path(tempfile.mkdtemp()) / "features.tsv"
    >>> _ = path.write_text(
    ...     "dataset\tsize\tnested_batches\tannotation_quality\n"
    ...     "cellxgene_census/mouse_pancreas_atlas\t301796\tYes\t3\n"
    ...     "cellxgene_census/hypomap\t384925\tNo\t2\n"
    ... )
    >>> ms.io.read_dataset_features(path, rename={"size": "n_cells"}, id_column="dataset")
                 dataset_id  n_cells  nested_batches  annotation_quality
    0  mouse_pancreas_atlas   301796               1                   3
    1               hypomap   384925               0                   2
    """
    sep = "," if Path(path).suffix == ".csv" else "\t"
    df = pd.read_csv(path, sep=sep)
    if id_column not in df:
        raise ValueError(f"Missing dataset id column {id_column!r}")
    df = df.rename(columns={**(rename or {}), id_column: "dataset_id"})
    df["dataset_id"] = df["dataset_id"].astype(str).str.split("/").str[-1]
    for col in df.columns.drop("dataset_id"):
        values = df[col].dropna()
        if (
            len(values)
            and not pd.api.types.is_numeric_dtype(values)
            and values.astype(str).str.lower().isin(list(_BOOLEAN)).all()
        ):
            df[col] = df[col].map(lambda v: _BOOLEAN[str(v).lower()] if pd.notna(v) else pd.NA).astype("Int64")
    return df


def write_dataset_features(features: pd.DataFrame, path: str | PathLike) -> None:
    """Write a dataset feature table to TSV, e.g. to curate computed features or add missing ones.

    Parameters
    ----------
    features
        Table with a ``dataset_id`` column (e.g. from :func:`~metricscape.pp.dataset_feature_table`).
    path
        Output file; read it back with :func:`~metricscape.io.read_dataset_features`.

    Examples
    --------
    >>> import pathlib, tempfile
    >>> import metricscape as ms
    >>> datasets = {
    ...     f"imbalance_{x}": ms.sim.simulate_dataset(n_cells=500, batch_imbalance=x, seed=i)
    ...     for i, x in enumerate((0.0, 0.6))
    ... }

    Export computed features, add what cannot be computed, and read the file back:

    >>> table = ms.pp.dataset_feature_table(datasets)[["dataset_id", "n_cells", "n_batches"]]
    >>> path = pathlib.Path(tempfile.mkdtemp()) / "features.tsv"
    >>> ms.io.write_dataset_features(table.assign(annotation_quality=[3, 1]), path)
    >>> ms.io.read_dataset_features(path)
          dataset_id  n_cells  n_batches  annotation_quality
    0  imbalance_0.0      500          4                   3
    1  imbalance_0.6      500          4                   1
    """
    features.to_csv(path, sep="\t", index=False)
