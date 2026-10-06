# metricscape

[![Tests][badge-tests]][tests]
[![Documentation][badge-docs]][documentation]

[badge-tests]: https://img.shields.io/github/actions/workflow/status/lueckenlab/metricscape/test.yaml?branch=main
[badge-docs]: https://app.readthedocs.org/projects/metricscape/badge/

A package for **exploratory analysis of benchmark metrics over a real or simulated search space**,
generalising the analyses from the `ba_interpretable_opsca` thesis notebooks (OpenProblems batch integration).

A *search space* is a set of points (datasets) described by covariates such as batch imbalance. It can be real
(dataset metadata) or simulated (`metricscape.sim`). Over it you can ask:

- `tl.metric_response` – does a metric drift with a covariate, for real methods or for controls?
- `tl.metric_correlation` / `tl.rank_agreement` – do metrics agree with each other / in method rankings?
- `tl.control_separation` – does a metric rank positive controls above negative controls?
- `pl.response_grid`, `pl.heatmap` – visualise the above.

```python
import metricscape as ms

scores = ms.io.read_scores_yaml("score_uns.yaml", drop_metrics=["kbet", "hvg_overlap"])
ex = ms.MetricExplorer(scores, metadata)  # metadata: dataset_id + covariates
ex.response("batch_imbalance_gc")
ex.control_separation()

# simulated space
space = ms.sim.SearchSpace({"imbalance": (0, 1)}).sample(50)
sim = ms.sim.simulate_scores(space, {("scvi", "ilisi"): lambda s: 0.8 - 0.5 * s["imbalance"]}, noise=0.02)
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
[pypi]: https://pypi.org/project/metricscape
[venv]: https://docs.python.org/3/tutorial/venv.html
