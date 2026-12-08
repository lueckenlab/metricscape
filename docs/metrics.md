# Interpreting metrics

A metric condenses a per-cell score — a gene-set score, sequencing depth, an embedding coordinate — into
one number. That number is not a verdict on its own. Reading it needs three answers:

1. **What does a high value mean?** Every metric here measures an amount of _structure_ or _association_.
2. **Is that structure wanted?** That depends on what the score and the covariate stand for, not on the
   metric.
3. **Compared with what?** A value is interpretable only against a reference computed on the same data.

Each metric's API page states what applies to that metric specifically: its definition, range, value under
no structure, and what it cannot detect. This page covers what applies to all of them.

## Metric families

| Family                 | Question                                                  | Depends on                                | Functions                                                                                           |
| ---------------------- | --------------------------------------------------------- | ----------------------------------------- | --------------------------------------------------------------------------------------------------- |
| Graph metrics          | How smooth is a score on the neighbour graph?             | the score **and** the graph               | {func}`~metricscape.metrics.morans_i`                                                               |
| Association statistics | How much does a score tell about a categorical covariate? | the score and the labels; never the graph | {func}`~metricscape.metrics.nmi`, {func}`~metricscape.metrics.auc`, {func}`~metricscape.metrics.r2` |

Graph metrics change between integrations, because each integration produces its own graph. For a fixed
score, association statistics do not: they are a property of the data and belong in a table of their own,
not beside per-model results, where a constant column reads as a finding.

## Direction: when is a high value good?

No metric in metricscape has a built-in good direction. The same high value is a success or a problem
depending on the score and the covariate:

| Score                                  | Measured against        | A high value means                    | Usually                  |
| -------------------------------------- | ----------------------- | ------------------------------------- | ------------------------ |
| cell-type marker score                 | graph (Moran's I)       | the graph keeps that biology together | desirable                |
| technical score, e.g. sequencing depth | graph (Moran's I)       | the graph retains technical structure | undesirable              |
| cell-type marker score                 | cell type               | the score identifies its population   | desirable                |
| cell-type marker score                 | batch, within cell type | the score also tracks batch           | undesirable — or biology |

Association with batch cannot by itself distinguish technical artefact from biology that genuinely differs
between batches: donor, disease state and collection site are confounded with batch by study design. A
measured association is batch-_associated_ information, not proof of an artefact. A signature such as an
interferon response may legitimately differ between cohorts.

The [gene-set evaluation notebook](notebooks/gene_set_evaluation.ipynb) uses the same statistic in both
readings: against sequencing depth, where higher is a concern, and against cell type, where higher is the
goal.

## Reference points

Raw values are not comparable across datasets, graphs or gene-set sizes, so never judge them against a
fixed threshold or a value from another study. Two references are available, and they answer different
questions.

**The metric's own null** is the value expected when the score carries no structure: about 0 for Moran's I,
and the values in {data}`~metricscape.metrics.ASSOCIATION_STATISTICS` for the association statistics. It
answers _is there any structure at all?_ Permutation-corrected statistics such as
{func}`~metricscape.metrics.nmi` are centred on their null by construction.

**A matched baseline** is the same metric on random gene sets of the same size, scored on the same data. It
answers _is there more structure than arbitrary genes would show here?_ This is usually the question that
matters, because random genes are not structureless: averaging many genes converges on the generic
expression axis, which is smooth on the graph and tracks sequencing depth. The baseline rises with set size,
so the comparison is only valid at matched size.
{meth}`~metricscape.genesets.GeneSetEvaluation.size_matched_floor` computes it for graph metrics and
{meth}`~metricscape.genesets.GeneSetEvaluation.covariate_association` for association statistics;
{func}`~metricscape.genesets.floor_gap` turns it into a percentile and a z-score.

A value can clear the null and still sit inside the baseline. That means the score carries the structure,
but no more of it than any gene set of its size does.

## Conditioning on a partition

When covariate levels differ in composition, an association statistic mixes two effects. A clean marker
for a cell type looks associated with batch simply because one batch contains more of those cells.
{func}`~metricscape.metrics.pooled_association` removes this by computing within each level of a partition,
usually a cell-type annotation, and pooling the results.

- Hold the partition **fixed** across everything you compare. A partition derived from the embedding being
  evaluated, such as clusters of each integration, makes the evaluation circular.
- Leave it out only when composition _is_ the association of interest, e.g. a marker score against cell type.
- Check how many partition levels and cells contributed. Levels that are too small or contain a single
  covariate level are skipped.

## Choosing an association statistic

|                               | {func}`~metricscape.metrics.nmi` | {func}`~metricscape.metrics.auc` | {func}`~metricscape.metrics.r2`      |
| ----------------------------- | -------------------------------- | -------------------------------- | ------------------------------------ |
| detects differences in        | location, spread and shape       | location (ranks)                 | location (means)                     |
| value under no association    | 0, chance-corrected              | 0.5                              | about (k − 1)/(n − 1), not corrected |
| robust to outliers            | yes (binned)                     | yes (ranks)                      | no                                   |
| reports which level is higher | no                               | no (folded)                      | no                                   |

Report `nmi`. The other two miss a covariate level whose score has the same centre but a different spread,
which is a common form of batch effect. They are useful as a second view of how much of the association is
a plain shift.

## Before reporting a value

- The score was computed on the matrix you think it was: `scanpy.tl.score_genes` reads `adata.raw` when
  present, and raw counts make every score track sequencing depth.
- The graph is intact: {func}`~metricscape.metrics.graph_coverage` reports no isolated cells.
- The value is shown against its matched baseline, not on its own.
- The direction you call good is stated, together with what the covariate stands for.
- Estimator settings that change the value, such as `n_bins` for `nmi`, are fixed and reported.
