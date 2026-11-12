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
    io.read_anndata
    io.read_gene_sets
    io.SCORE_COLUMNS
```

## Gene sets

Resolving gene sets read with `io.read_gene_sets` against the data, scoring them under the workflow's
`gene_score:<set>` convention, drawing size- and expression-matched controls, and evaluating the sets
against those controls. See the [gene-set evaluation notebook](notebooks/gene_set_evaluation.ipynb).

```{eval-rst}
.. module:: metricscape.genesets
.. currentmodule:: metricscape
```

### Resolving and scoring

```{eval-rst}
.. autosummary::
    :toctree: generated

    genesets.match_genes
    genesets.score_gene_sets
    genesets.score_values
    genesets.SCORE_PREFIX
```

### Random controls

```{eval-rst}
.. autosummary::
    :toctree: generated

    genesets.expression_profile
    genesets.matched_random_sets
    genesets.gene_subsets
```

### Evaluation

Two separate questions: whether a gene set carries batch-associated information in the expression
data (`batch_information`), and what the metric scores for a set of that size for no biological
reason (`size_matched_floor`, `floor_gap`). `GeneSetEvaluation` runs both on shared control draws; the
module-level functions are one-call shortcuts.

```{eval-rst}
.. autosummary::
    :toctree: generated

    genesets.GeneSetEvaluation
    genesets.batch_information
    genesets.size_matched_floor
    genesets.floor_gap
    genesets.RANDOM
    genesets.DEFAULT_SIZES
```

## Metrics

Graph metrics shared with the scAtlasTb workflow, and statistics for the association between a per-cell
score and a batch grouping.

```{eval-rst}
.. module:: metricscape.metrics
.. currentmodule:: metricscape

.. autosummary::
    :toctree: generated

    metrics.morans_i
    metrics.graph_coverage
    metrics.get_metric
    metrics.METRICS
    metrics.GRAPH_KEY
    metrics.pooled_batch_statistics
    metrics.batch_nmi
    metrics.batch_auc
    metrics.batch_r2
    metrics.BATCH_STATISTICS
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

### Simulated datasets and method surrogates

```{eval-rst}
.. currentmodule:: metricscape

.. autosummary::
    :toctree: generated

    sim.simulate_dataset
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
    pl.heatmap
    pl.floor_curve
    pl.batch_information
```
