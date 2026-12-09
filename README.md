# metricscape

[![Tests][badge-tests]][tests]
[![Documentation][badge-docs]][documentation]

[badge-tests]: https://img.shields.io/github/actions/workflow/status/lueckenlab/metricscape/test.yaml?branch=main
[badge-docs]: https://app.readthedocs.org/projects/metricscape/badge/

A package for **exploratory analysis of benchmark metrics over a real or simulated search space**,
generalising the analyses from the `ba_interpretable_opsca` thesis notebooks (OpenProblems batch integration).

A *search space* is a set of points (datasets) described by covariates such as batch imbalance. It can be real
(dataset metadata, `pp.dataset_features`) or simulated (`metricscape.sim`). Over it you can ask:

- `tl.metric_response` / `tl.pooled_response` / `tl.mixed_response` – does a metric drift with a covariate? Per-method
  fits report FDR, the R²/p-value criteria of the thesis and Cook's distance to flag single-dataset trends.
- `tl.control_drift` – does a metric drift for *controls*, whose quality is fixed? Then the drift is a metric artefact.
- `tl.control_separation` / `tl.control_ordering` – does a metric rank positive controls above negative controls?
- `tl.metric_correlation` / `tl.rank_agreement` / `tl.metric_feature_correlation` – redundancy and confounding.
- `pp.scale_by_controls` – rescale scores to the per-dataset control range before comparing datasets.

Scores are long-format tables; input data are [AnnData](https://anndata.readthedocs.io) objects.
Search spaces can be built in three ways:

1. **Real datasets** – read OpenProblems runs (`io.read_runs`) and describe each dataset by properties computed from
   its AnnData or `.h5ad` file with `pp.dataset_feature_table` (size, batch and cell-type imbalance, nesting,
   cell-type overlap, batch–cell-type confounding, donor/tissue counts and, optionally, sparsity and the variance
   explained by batch vs cell type). Properties that cannot be computed (e.g. annotation quality) or that you want to
   override come from a TSV file (`io.read_dataset_features`) and are combined with `pp.merge_dataset_features`,
   which warns where provided values disagree with the data.
2. **Perturbed real datasets** – vary one property within an AnnData: `sim.subsample_batches` (batch imbalance),
   `sim.subsample_cell_types` (cell-type imbalance),
   `sim.restrict_cell_types` (partial overlap), `sim.coarsen_labels` (granularity), `sim.pseudo_batches` (null),
   `sim.subset_by` (more, smaller datasets). Each records its parameters in `adata.uns["perturbation"]`, and
   `sim.evaluate_datasets` scores the perturbed AnnData objects with these parameters as covariates.
3. **Simulated datasets** – `sim.simulate_dataset` returns an AnnData with known ground truth (imbalance, nested batch
   effects, partial overlap, sub-types; perfectly integrated data in `obsm["X_true"]`), integrated by surrogates
   (`sim.integrate`, `sim.overcorrect`, `sim.drift_islands`) and the
   [OpenProblems control methods](https://github.com/openproblems-bio/task_batch_integration) (`metricscape.controls`,
   using `scanpy` for PCA), then scored with any `metric(adata, use_rep)` (e.g. `scib-metrics` wrappers) via
   `sim.simulate_space` + `sim.evaluate_datasets` (or the shortcut `sim.evaluate_space`). Method embeddings are kept
   in each dataset's `obsm`. `sim.simulate_like` forces characteristics named as in `pp.dataset_features` (e.g. a
   real dataset's), calibrating confounding and batch-effect strength, so one characteristic can be varied while the
   others stay at a real dataset's values; `sim.characteristic_fit` reports target vs achieved values.

```python
import metricscape as ms

# dataset properties: computed from the data, completed by a curated TSV
computed = ms.pp.dataset_feature_table({"pancreas": "pancreas.h5ad", "lung": "lung.h5ad"}, nesting_keys=["donor_id"])
ms.io.write_dataset_features(computed, "dataset_features.tsv")  # curate, add e.g. annotation_quality
metadata = ms.pp.merge_dataset_features(computed, ms.io.read_dataset_features("dataset_features.tsv"))

# real benchmark results
scores = ms.io.read_runs(["results/run_2025-10-11"], drop_metrics=["kbet", "hvg_overlap"])
ex = ms.MetricExplorer(scores, metadata)  # or a path to a TSV with dataset_id + covariates
ex.response("batch_imbalance_gini", diagnostics=True).query("passes")
ex.control_drift("batch_imbalance_gini")
ex.scaled().pooled_response("batch_imbalance_gini")

# simulated datasets scored by your metrics
space = ms.sim.SearchSpace({"batch_imbalance": (0, 0.8), "group_effect": (0, 5)}).sample(30)
sim = ms.sim.evaluate_space(space, {"ilisi": my_ilisi, "ari": my_ari})  # f(adata, use_rep) -> float
ms.MetricExplorer(sim).control_drift("batch_imbalance")

# OpenProblems controls on a real dataset, stored in adata.obsm["X_<control>"]
ms.controls.run_controls(adata, batch_key="batch", label_key="cell_type", layer="normalized")

# perturb a real dataset and score the perturbed AnnData objects
datasets = {f"imbalance_{x}": ms.sim.subsample_batches(adata, imbalance=x) for x in (0.0, 0.3, 0.6)}
perturbed = ms.sim.evaluate_datasets(datasets, {"ilisi": my_ilisi}, features=True)
ms.MetricExplorer(perturbed).control_drift("batch_imbalance")
```

## Getting started

Please refer to the [documentation][],
in particular, the [API documentation][], the tutorial and the use cases, which force series of datasets differing in
batch imbalance, nested batch effects, cell-type overlap, sub-type structure or several characteristics at once, and
show how the scIB metrics behave across them (`pip install metricscape[scib]` for the scIB metric wrappers).

## Installation

You need to have Python 3.12 or newer installed on your system.
If you don't have Python installed, we recommend installing [uv][].

We recommend managing dependencies in project-specific virtual environments to avoid dependency conflicts.
This is most convenient using package managers such as [uv][].
Choose from the options below to install metricscape:

<!--
1. Add the latest release of `metricscape` from [PyPI][] to your `uv` project:

   ```bash
   uv add metricscape
   ```

1. Install the latest release into a [standard virtual environment][venv]:

   ```bash
   (after activating your venv)
   pip install metricscape
   ```

-->

1. Install the latest development version:

   ```bash
   pip install git+https://github.com/lueckenlab/metricscape.git  # (or `uv add`)
   ```

## Release notes

See the [changelog][].

## Contact

For questions and help requests, you can reach out in the [scverse discourse][].
If you found a bug, please use the [issue tracker][].

## Citation

> t.b.a

[uv]: https://github.com/astral-sh/uv
[scverse discourse]: https://discourse.scverse.org/
[issue tracker]: https://github.com/lueckenlab/metricscape/issues
[tests]: https://github.com/lueckenlab/metricscape/actions/workflows/test.yaml
[documentation]: https://metricscape.readthedocs.io
[changelog]: https://metricscape.readthedocs.io/page/changelog.html
[api documentation]: https://metricscape.readthedocs.io/page/api.html
[pypi]: https://pypi.org/project/metricscape
[venv]: https://docs.python.org/3/tutorial/venv.html
