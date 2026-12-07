"""High-level entry point bundling data, annotations and analyses."""

from __future__ import annotations

from collections.abc import Iterable

import pandas as pd

from . import pl, pp, tl


class MetricExplorer:
    """Explore metric behaviour over a real or simulated search space.

    Parameters
    ----------
    scores
        Long score table (see :mod:`metricscape.io`); for simulations use
        :func:`metricscape.sim.simulate_scores`.
    metadata
        Optional per-dataset table with a ``dataset_id`` column holding covariates
        (e.g. batch imbalance). Merged into the scores. Not needed if ``scores``
        already carries the covariates (simulated spaces).
    controls, metric_types
        Optional overrides of :data:`~metricscape.pp.DEFAULT_CONTROLS` and
        :data:`~metricscape.pp.DEFAULT_METRIC_TYPES`.

    Examples
    --------
    Simulate a method whose ``ilisi`` drifts with batch imbalance, plus a positive
    (``embed_cell_types``) and a negative (``shuffle_integration``) control:

    >>> import numpy as np
    >>> import metricscape as ms
    >>> space = ms.sim.SearchSpace({"imbalance": (0, 1)}).sample(20)
    >>> scores = ms.sim.simulate_scores(
    ...     space,
    ...     {
    ...         ("scvi", "ilisi"): lambda s: 0.8 - 0.5 * s["imbalance"],
    ...         ("scvi", "ari"): lambda s: np.full(len(s), 0.7),
    ...         ("embed_cell_types", "ilisi"): lambda s: np.full(len(s), 0.4),
    ...         ("embed_cell_types", "ari"): lambda s: np.full(len(s), 0.9),
    ...         ("shuffle_integration", "ilisi"): lambda s: np.full(len(s), 0.6),
    ...         ("shuffle_integration", "ari"): lambda s: np.full(len(s), 0.1),
    ...     },
    ...     noise=0.02,
    ... )
    >>> ex = ms.MetricExplorer(scores)

    Only the real method's ``ilisi`` responds to imbalance:

    >>> ex.response("imbalance").round(3)
      metric_id method_id   n  slope  pvalue     r2
    0       ari      scvi  20 -0.012   0.249  0.073
    1     ilisi      scvi  20 -0.518   0.000  0.991

    ``ari`` ranks the positive control above the negative one, ``ilisi`` does not
    (shuffling mixes batches perfectly):

    >>> ex.control_separation()
    ari      1.0
    ilisi    0.0
    Name: auc, dtype: float64

    For real benchmarks, read scores with :func:`metricscape.io.read_scores_yaml` and pass
    per-dataset covariates as ``metadata``.
    """

    def __init__(
        self,
        scores: pd.DataFrame,
        metadata: pd.DataFrame | None = None,
        controls: dict[str, str] | None = None,
        metric_types: dict[str, str] | None = None,
    ):
        df = scores
        if metadata is not None:
            df = df.merge(metadata, on="dataset_id", how="inner")
        df = pp.annotate_controls(df, controls)
        self.data = pp.annotate_metric_types(df, metric_types)

    def response(self, covariate: str, controls: bool = False, **kwargs) -> pd.DataFrame:
        """Per-metric, per-method linear response to ``covariate`` (see :func:`metricscape.tl.metric_response`).

        Parameters
        ----------
        controls
            Analyse control methods instead of real methods.
        """
        return tl.metric_response(self._methods(controls), covariate, **kwargs)

    def _methods(self, controls: bool = False) -> pd.DataFrame:
        group = "control method" if controls else "non-control method"
        return self.data[self.data["control_group"] == group]

    def correlation(self, **kwargs) -> pd.DataFrame:
        """Metric correlation across runs (see :func:`metricscape.tl.metric_correlation`)."""
        return tl.metric_correlation(self.data, **kwargs)

    def rank_agreement(self, **kwargs) -> pd.DataFrame:
        """Agreement of method rankings between metrics (see :func:`metricscape.tl.rank_agreement`)."""
        return tl.rank_agreement(self.data[self.data["control_group"] == "non-control method"], **kwargs)

    def control_drift(self, covariate: str, **kwargs) -> pd.DataFrame:
        """Response of control methods to ``covariate`` (see :func:`metricscape.tl.control_drift`)."""
        return tl.control_drift(self.data, covariate, **kwargs)

    def pooled_response(self, covariate: str, controls: bool = False, **kwargs) -> pd.DataFrame:
        """One slope per metric with method intercepts (see :func:`metricscape.tl.pooled_response`)."""
        return tl.pooled_response(self._methods(controls), covariate, **kwargs)

    def mixed_response(self, covariate: str, controls: bool = False, **kwargs) -> pd.DataFrame:
        """Mixed model per metric (see :func:`metricscape.tl.mixed_response`)."""
        return tl.mixed_response(self._methods(controls), covariate, **kwargs)

    def feature_correlation(self, features: str | list[str], controls: bool = False, **kwargs) -> pd.DataFrame:
        """Metric-feature rank correlation per method (see :func:`metricscape.tl.metric_feature_correlation`)."""
        return tl.metric_feature_correlation(self._methods(controls), features, **kwargs)

    def control_ordering(self) -> pd.DataFrame:
        """Mean score per control role (see :func:`metricscape.tl.control_ordering`)."""
        return tl.control_ordering(self.data)

    def scaled(self, **kwargs) -> MetricExplorer:
        """New explorer with scores scaled to the control range (see :func:`metricscape.pp.scale_by_controls`)."""
        new = object.__new__(MetricExplorer)
        new.data = pp.scale_by_controls(self.data, **kwargs)
        return new

    def control_separation(self) -> pd.Series:
        """Positive-vs-negative control separation per metric (see :func:`metricscape.tl.control_separation`)."""
        return tl.control_separation(self.data)

    def metric_validity(
        self, covariates: str | Iterable[str] = (), graded: pd.DataFrame | None = None, **kwargs
    ) -> pd.DataFrame:
        """Check whether each metric measures what it claims to measure (see :func:`metricscape.tl.metric_validity`).

        Parameters
        ----------
        covariates
            Dataset properties (columns of ``MetricExplorer.data``) the metrics should not depend on.
        graded
            Scores of graded integrations with known quality
            (see :func:`metricscape.sim.evaluate_graded_integrations`).
        """
        covariates = [covariates] if isinstance(covariates, str) else list(covariates)
        return tl.metric_validity(self.data, covariates, graded=graded, **kwargs)

    def plot_controls(self, covariate: str, metrics: list[str] | None = None, **kwargs):
        """Metric vs covariate coloured by control role (see :func:`metricscape.pl.control_scatter`)."""
        return pl.control_scatter(self.data, covariate, metrics=metrics, **kwargs)

    def plot_response(self, metric: str, covariate: str, **kwargs):
        """Plot ``metric`` against ``covariate`` per method (see :func:`metricscape.pl.response_grid`)."""
        return pl.response_grid(self.data, metric, covariate, **kwargs)
