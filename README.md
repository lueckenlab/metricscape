# metricscape

[![Tests][badge-tests]][tests]
[![Documentation][badge-docs]][documentation]

[badge-tests]: https://img.shields.io/github/actions/workflow/status/lueckenlab/metricscape/test.yaml?branch=main
[badge-docs]: https://app.readthedocs.org/projects/metricscape/badge/

A package for **exploratory analysis of benchmark metrics over a real or simulated search space**,
generalising the analyses from the `ba_interpretable_opsca` thesis notebooks (OpenProblems batch integration).

A _search space_ is a set of points (datasets) described by covariates such as batch imbalance. It can be real
(dataset metadata, `pp.dataset_features`) or simulated (`metricscape.sim`). Over it you can ask:

- `tl.metric_response` / `tl.pooled_response` / `tl.mixed_response` – does a metric drift with a covariate? Per-method
  fits report FDR, the R²/p-value criteria of the thesis and Cook's distance to flag single-dataset trends.
- `tl.control_drift` – does a metric drift for _controls_, whose quality is fixed? Then the drift is a metric artefact.
- `tl.control_separation` / `tl.control_ordering` – does a metric rank positive controls above negative controls?
- `tl.metric_correlation` / `tl.rank_agreement` / `tl.metric_feature_correlation` – redundancy and confounding.
- `pp.scale_by_controls` – rescale scores to the per-dataset control range before comparing datasets.

Scores are long-format tables; input data are [AnnData](https://anndata.readthedocs.io) objects.
Search spaces can be built in three ways:

1. **Real datasets** – read OpenProblems runs (`io.read_runs`) and describe each dataset's AnnData with
   `pp.dataset_features` (batch-size Gini/CV, nesting, cell-type overlap, isolated labels, granularity proxy).
2. **Perturbed real datasets** – vary one property within an AnnData: `sim.subsample_batches` (imbalance),
   `sim.restrict_cell_types` (partial overlap), `sim.coarsen_labels` (granularity), `sim.pseudo_batches` (null),
   `sim.subset_by` (more, smaller datasets). Each records its parameters in `adata.uns["perturbation"]`, and
   `sim.evaluate_datasets` scores the perturbed AnnData objects with these parameters as covariates.
3. **Simulated datasets** – `sim.simulate_dataset` returns a dataset with known ground truth: the uncorrected data in
   `X`, the batch-free truth (biology + optional cell cycle + noise) in `obsm["X_true"]` and the batch effect in
   `obsm["batch_shift"]`. Cell types are equidistant, a lineage `"hierarchy"` or a `"trajectory"`; batch imbalance,
   batch effect strength and a batch-specific cell type (`composition`) are set directly. Method surrogates of known
   quality are built from these parts: `sim.integrate(strength=...)` removes part of the batch effect,
   `sim.attenuate_biology(strength=...)` removes part of the biology, `sim.overcorrect` and `sim.drift_islands`
   distort it. Datasets are scored with any `metric(adata, use_rep)` (e.g. `scib-metrics` wrappers) via
   `sim.simulate_space` + `sim.evaluate_datasets` (or the shortcut `sim.evaluate_space`), optionally with the
   [OpenProblems control methods](https://github.com/openproblems-bio/task_batch_integration) (`metricscape.controls`,
   using `scanpy` for PCA). Method embeddings are kept in each dataset's `obsm`.

**Axiom checks** – `metricscape.eval` has one `is_<criterion>` function per desirable metric property (anonymity,
label and batch clones, symmetry, homogeneity, IIA, consistency, monotonicity, Pareto, global structure, isometry,
scale, dimension, density, hyperparameters, batch weighting). Each check returns a pass/fail with a graded
violation and, on failure, a counterexample; `eval.run_checks` repeats them over random scenarios. The
[metric axioms notebook][metric axioms] runs them for NMI, ARI, cLISI, iLISI, kBET, BRAS,
cell cycle conservation and sBEE, and [proofs page][metric axiom proofs] proves the
axioms that hold for every input.

```python
import metricscape as ms

# real benchmark results
scores = ms.io.read_runs(["results/run_2025-10-11"], drop_metrics=["kbet", "hvg_overlap"])
ex = ms.MetricExplorer(scores, metadata)  # metadata: dataset_id + covariates
ex.response("batch_imbalance_gini", diagnostics=True).query("passes")
ex.control_drift("batch_imbalance_gini")
ex.scaled().pooled_response("batch_imbalance_gini")

# simulated datasets scored by your metrics
space = ms.sim.SearchSpace({"batch_imbalance": (0, 0.5), "batch_effect": (0.5, 2)}).sample(30)
sim = ms.sim.evaluate_space(space, {"ilisi": my_ilisi, "ari": my_ari})  # f(adata, use_rep) -> float
ms.MetricExplorer(sim).control_drift("batch_imbalance")

# does a metric satisfy an axiom? (with a counterexample if not)
res = ms.eval.is_symmetric(my_ilisi, "batch")
res.passed, res.violation, res.counterexample["text"] if res.counterexample else None

# OpenProblems controls on a real dataset, stored in adata.obsm["X_<control>"]
ms.controls.run_controls(adata, batch_key="batch", label_key="cell_type", layer="normalized")

# perturb a real dataset and score the perturbed AnnData objects
datasets = {f"imbalance_{x}": ms.sim.subsample_batches(adata, imbalance=x) for x in (0.0, 0.3, 0.6)}
perturbed = ms.sim.evaluate_datasets(datasets, {"ilisi": my_ilisi}, features=True)
ms.MetricExplorer(perturbed).control_drift("batch_imbalance")
```

## Getting started

Please refer to the [documentation][],
in particular, the [API documentation][].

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
[metric axioms]: https://metricscape.readthedocs.io/page/notebooks/metric_axioms.html
[metric axiom proofs]: https://metricscape.readthedocs.io/page/metric_axioms_proofs.html
[pypi]: https://pypi.org/project/metricscape
[venv]: https://docs.python.org/3/tutorial/venv.html
