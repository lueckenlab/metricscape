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

## Simulation

```{eval-rst}
.. module:: metricscape.sim
.. currentmodule:: metricscape

.. autosummary::
    :toctree: generated

    sim.SearchSpace
    sim.simulate_scores
```

### Simulated datasets

```{eval-rst}
.. currentmodule:: metricscape

.. autosummary::
    :toctree: generated

    sim.simulate_dataset
    sim.assign_batches
    sim.batch_sizes
    sim.control_methods
    sim.simulate_space
    sim.evaluate_datasets
    sim.evaluate_space
```

### Method surrogates

Embeddings of known quality, built from the parts a simulated dataset stores (`X`, `obsm["X_true"]`, `obsm["batch_shift"]`).

```{eval-rst}
.. currentmodule:: metricscape

.. autosummary::
    :toctree: generated

    sim.integrate
    sim.attenuate_biology
    sim.knob_embedding
    sim.overcorrect
    sim.drift_islands
```

### Perturbing real datasets

```{eval-rst}
.. currentmodule:: metricscape

.. autosummary::
    :toctree: generated

    sim.subsample_batches
    sim.pseudo_batches
    sim.restrict_cell_types
    sim.coarsen_labels
    sim.subset_by
```

### Perturbations for axiom checks

```{eval-rst}
.. currentmodule:: metricscape

.. autosummary::
    :toctree: generated

    sim.scale_cells
    sim.split_batch
    sim.split_label_clones
    sim.change_density
    sim.change_shape
    sim.transform_embedding
    sim.change_dimensions
```

## Axiom checks

One `is_<criterion>` function per desirable property of a metric (see `docs/social_choice_axioms_sc.md`). Each returns a
{class}`~metricscape.eval.CheckResult` with a graded violation and, if the metric fails, a counterexample.

```{eval-rst}
.. module:: metricscape.eval
.. currentmodule:: metricscape

.. autosummary::
    :toctree: generated

    eval.is_anonymous
    eval.is_independent_of_label_clones
    eval.is_independent_of_batch_clones
    eval.is_symmetric
    eval.is_homogeneous
    eval.is_iia
    eval.is_consistent
    eval.is_monotonic
    eval.is_pareto
    eval.is_sensitive_to_global_structure
    eval.is_isometry_invariant
    eval.is_scale_invariant
    eval.is_dimension_robust
    eval.is_density_robust
    eval.is_hyperparameter_robust
    eval.is_batch_weighted
```

### Running and summarising checks

```{eval-rst}
.. currentmodule:: metricscape

.. autosummary::
    :toctree: generated

    eval.run_checks
    eval.summarize
    eval.CheckResult
    eval.CHECKS
    eval.DEFAULT_SPACE
    eval.DEFAULT_SIM
    eval.simulate
    eval.standard_candidates
    eval.diverse_candidates
    eval.score
    eval.toy_batch_mixing
    eval.toy_label_purity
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
    pl.heatmap
```
