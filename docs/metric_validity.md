# Validating metrics

Integration benchmarks rank methods by metrics such as iLISI, kBET, ARI or NMI, grouped into
_batch correction_ and _bio-conservation_ metrics as in scIB (Luecken et al., 2022). A ranking is only as good
as its metrics: a batch-correction metric that drops whenever batches are imbalanced, or that improves when
biological structure is destroyed, can reorder methods for reasons unrelated to integration quality.

{func}`metricscape.tl.metric_validity` asks of every metric: **does it measure what it claims to measure?**
It answers with five checks, each with a pass/fail threshold, and a verdict per metric. This page explains
what the checks mean and how to read them; the [tutorial](notebooks/tutorial.ipynb) (section 7) runs them on
two toy metrics.

## Two kinds of evidence

### Controls with a fixed quality

The [OpenProblems control methods](https://github.com/openproblems-bio/task_batch_integration)
({mod}`metricscape.controls`) produce embeddings whose quality does not depend on the dataset: the
_positive_ controls embed cells by their cell-type label (`embed_cell_types`), the _negative_ controls
shuffle cells (`shuffle_integration*`) and the _baseline_ controls are a PCA of the unintegrated data
(`no_integration*`). They are available for real benchmarks, so the two control checks work on real data.

### Graded integrations of known quality

Real methods differ in batch correction and bio-conservation at the same time, and their true quality is
unknown. {func}`metricscape.sim.graded_integrations` builds method surrogates that degrade **one** of the two
in controlled steps, from 0 (worst) to 1 (perfect). They start from an unintegrated simulated dataset
({func}`metricscape.sim.simulate_dataset` with `bio_signal=1, batch_removal=0`), whose biological part,
batch part and noise are known:

- _graded batch correction_ removes a fraction of the batch part, leaving the cell-type structure intact.
  Level `q` gives the same embedding as simulating the same cells with `batch_removal=q`;
- _graded bio-conservation_: {func}`metricscape.sim.partial_shuffle` starts from the perfectly integrated
  embedding (no batch part) and shuffles a growing fraction of cells, as a partial version of the
  `shuffle_integration` control. Batches stay perfectly corrected, but the shuffled cells lose their
  biological neighbours. This differs from lowering `bio_signal`, which pulls all cell types together.

{func}`metricscape.sim.evaluate_graded_integrations` scores them with your metrics. The integration quality
is stored in `true_quality` and which aspect was degraded in `quality_type` (`batch` or `bio`, matching the
metric types of {func}`metricscape.pp.annotate_metric_types`). {func}`metricscape.tl.quality_response`
summarises how each metric responds, and {func}`metricscape.pl.quality_response` plots it.

## The five checks

Each check runs only when its input is given; checks that could not run are reported as missing and do not
count towards the verdict. Default thresholds are in {data}`metricscape.tl.VALIDITY_CRITERIA` and can be
changed with `thresholds={...}`. Thresholds given in metric units (marked below) assume scores between 0 and 1.

| Check                 | Question                                                                  | Computed as                                                                                                              | Passes if | Needs                  |
| --------------------- | ------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------ | --------- | ---------------------- |
| `control_separation`  | Does the metric score the positive control above the reference control?   | Probability that a random positive-control score exceeds a random reference-control score (AUC; 0.5 = chance)            | ≥ 0.9     | controls               |
| `control_drift`       | Does the score of a fixed-quality control change with a dataset property? | Largest significant (FDR < 0.05) slope of a control's score on the covariate, times the covariate's range (metric units) | < 0.1     | controls, `covariates` |
| `quality_correlation` | Does the score rise with the true quality of the metric's own type?       | Spearman ρ between score and `true_quality`, averaged over datasets                                                      | ≥ 0.8     | graded integrations    |
| `dynamic_range`       | Does the score move enough to tell a bad from a perfect integration?      | Score of the perfect minus score of the worst integration of its own type (metric units)                                 | ≥ 0.1     | graded integrations    |
| `off_target_effect`   | Does the metric reward degrading the _other_ aspect?                      | Dynamic range along the other quality type (metric units); should be close to 0                                          | > −0.1    | graded integrations    |

## How to read a failure

### `control_separation`

The metric cannot tell a perfect label embedding from a bad one. Bio-conservation metrics are compared with the
shuffled negative controls. Batch-correction metrics are compared with the unintegrated baseline instead,
because shuffling cells mixes batches perfectly, so a batch-correction metric is _expected_ to score the
negative controls well ({data}`metricscape.tl.REFERENCE_CONTROLS`). A failure for a batch-correction metric
often means cell types are batch-specific, so even a perfect label embedding keeps batches apart.

### `control_drift`

The metric depends on the dataset rather than on the method, as reported for iLISI and kBET under batch
imbalance. `drift_source` names the covariate and the control with the largest drift. Rescaling scores to the
per-dataset control range ({func}`metricscape.pp.scale_by_controls`) or a metric that accounts for batch
composition can remove it.

### `quality_correlation` and `dynamic_range`

The metric does not follow integration quality, or follows it so weakly that real differences between
methods disappear in noise. The two are complementary: a metric that rises by 0.01 from the worst to the
perfect integration has a perfect correlation but is useless for ranking methods.

### `off_target_effect`

A negative value means the metric prefers the worse integration of the other kind. For a batch-correction
metric, this means it improves when biological structure is shuffled away: the failure mode that lets
batch-mixing metrics reward overcorrection. For a bio-conservation metric, it means it improves when batch
effects are left in.

## Reading the result

{func}`metricscape.tl.metric_validity` (or {meth}`metricscape.MetricExplorer.metric_validity`) returns one row
per metric with:

- `metric_type` and `reference_control`;
- one column per check, plus `drift_source` and the `monotonicity` of the quality response (the fraction of
  quality steps in which the score goes up);
- `most_similar` and `max_corr`: the metric most correlated with it across all runs, to spot redundant metrics.
  These are reported for information and are not a check;
- `n_checks` (how many checks ran), `failed` (which failed) and the `verdict`: `pass` if every check that ran
  passed, `fail` if at least one failed, `not tested` if none could run.

{func}`metricscape.tl.validity_checks` returns the pass/fail table behind the verdict, and
{func}`metricscape.pl.metric_validity` draws it as a grid.

```python
import metricscape as ms

unintegrated = ms.sim.simulate_dataset(n_cells=2000, n_batches=4, batch_removal=0)
datasets = {f"imbalance_{x}": ms.sim.subsample_batches(unintegrated, imbalance=x) for x in (0, 0.2, 0.4, 0.6)}
metrics = {"ilisi": my_ilisi, "ari": my_ari}  # f(adata, use_rep) -> float

graded = ms.sim.evaluate_graded_integrations(datasets, metrics)
scores = ms.sim.evaluate_datasets(datasets, metrics)  # OpenProblems controls by default
validity = ms.MetricExplorer(scores).metric_validity("batch_imbalance", graded=graded)
ms.pl.metric_validity(validity)
```

On real benchmarks without a known batch effect, run the control checks only, or degrade bio-conservation
alone starting from a good integration:
`ms.sim.evaluate_graded_integrations(datasets, metrics, quality_types=["bio"], use_rep="X_scvi")`.

## Limitations

- A `pass` means the metric survived these checks, not that it is correct in general. The graded integrations
  are simplified: removing an exact, known batch shift is easier than real integration, and shuffling cells is a
  cruder loss of biology than real overcorrection, which merges similar cell types.
- In {func}`metricscape.sim.simulate_dataset`, batches and cell types are equally far apart at the extremes of
  the knobs. A metric that confuses batch with cell-type variance can still follow the graded batch correction
  there; it shows up in `off_target_effect` and `control_separation` instead.
- The graded checks are only as realistic as the simulated data. Run them over a search space that covers
  the dataset properties of your benchmark (e.g. batch imbalance, partial cell-type overlap).
- `control_drift` fits a straight line per control and covariate; strongly non-linear drift may be
  underestimated. Plot it with {meth}`metricscape.MetricExplorer.plot_controls`.
- The default thresholds are starting points. Adjust them to the scale and noise of your metrics.
- kNN-based metrics are undefined on the `embed_cell_types` control: it places every cell of a cell type on one
  point, so the neighbours chosen among them depend only on how ties are broken. Score such metrics on
  `embed_cell_types_jittered` instead.
