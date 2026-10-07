# API

```{eval-rst}
.. module:: metricscape
.. currentmodule:: metricscape

.. autosummary::
    :toctree: generated

    MetricExplorer
```

## Input/output

```{eval-rst}
.. module:: metricscape.io
.. currentmodule:: metricscape

.. autosummary::
    :toctree: generated

    io.read_scores
    io.read_scores_yaml
    io.read_runs
    io.read_dataset_features
    io.write_dataset_features
    io.SCORE_COLUMNS
```

## Preprocessing

```{eval-rst}
.. module:: metricscape.pp
.. currentmodule:: metricscape

.. autosummary::
    :toctree: generated

    pp.annotate_controls
    pp.annotate_metric_types
    pp.scale_by_controls
    pp.DEFAULT_CONTROLS
    pp.DEFAULT_METRIC_TYPES
```

### Dataset features

```{eval-rst}
.. currentmodule:: metricscape

.. autosummary::
    :toctree: generated

    pp.dataset_features
    pp.dataset_feature_table
    pp.compare_dataset_features
    pp.merge_dataset_features
    pp.DEFAULT_COUNT_KEYS
    pp.DEFAULT_VALUE_KEYS
    pp.gini
    pp.coefficient_of_variation
    pp.nesting
    pp.isolated_labels
```

## Control methods

NumPy ports of the [OpenProblems batch-integration](https://github.com/openproblems-bio/task_batch_integration) controls.

```{eval-rst}
.. module:: metricscape.controls
.. currentmodule:: metricscape

.. autosummary::
    :toctree: generated

    controls.run_controls
    controls.embed_cell_types
    controls.embed_cell_types_jittered
    controls.shuffle_integration
    controls.shuffle_integration_by_batch
    controls.shuffle_integration_by_cell_type
    controls.no_integration
    controls.no_integration_batch
    controls.pca
    controls.CONTROL_TYPES
```

## Metrics

Wrappers of [scib-metrics](https://scib-metrics.readthedocs.io) (optional dependency, `pip install metricscape[scib]`).

```{eval-rst}
.. module:: metricscape.metrics
.. currentmodule:: metricscape

.. autosummary::
    :toctree: generated

    metrics.scib_metrics
    metrics.METRICS
```

## Simulation

```{eval-rst}
.. module:: metricscape.sim
.. currentmodule:: metricscape

.. autosummary::
    :toctree: generated

    sim.SearchSpace
    sim.simulate_scores
```

### Simulated datasets and method surrogates

```{eval-rst}
.. currentmodule:: metricscape

.. autosummary::
    :toctree: generated

    sim.simulate_dataset
    sim.simulate_like
    sim.characteristic_fit
    sim.FEATURE_PARAMS
    sim.CALIBRATED_FEATURES
    sim.batch_sizes
    sim.integrate
    sim.overcorrect
    sim.drift_islands
    sim.control_methods
    sim.simulate_space
    sim.evaluate_datasets
    sim.evaluate_space
```

### Perturbing real datasets

```{eval-rst}
.. currentmodule:: metricscape

.. autosummary::
    :toctree: generated

    sim.subsample_batches
    sim.subsample_cell_types
    sim.pseudo_batches
    sim.restrict_cell_types
    sim.coarsen_labels
    sim.subset_by
```

## Tools

```{eval-rst}
.. module:: metricscape.tl
.. currentmodule:: metricscape

.. autosummary::
    :toctree: generated

    tl.metric_response
    tl.pooled_response
    tl.mixed_response
    tl.metric_feature_correlation
    tl.control_drift
    tl.control_separation
    tl.control_ordering
    tl.metric_correlation
    tl.rank_agreement
    tl.feature_correlation
    tl.covariate_spread
    tl.coverage
    tl.fdr_bh
```

## Plotting

```{eval-rst}
.. module:: metricscape.pl
.. currentmodule:: metricscape

.. autosummary::
    :toctree: generated

    pl.response_grid
    pl.control_scatter
    pl.feature_pairs
    pl.umaps
    pl.heatmap
```
