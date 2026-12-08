# Validating Moran's I on gene-set scores

Moran's I of a per-cell gene-set score is a label-free bio-conservation measure: it is high when cells
that are neighbours on the integration graph have similar scores. This page is a plan for showing that the
measure can be trusted, and which function answers each step. It has to establish three things:

1. **The measure responds to the biology you specify**, not to generic smoothness of the graph.
2. **It is not a disguised batch-separation score.** An embedding that failed to mix studies could keep
   study-specific scores smooth and still score well.
3. **The differences it reports exceed its own run-to-run noise.**

Correlating Moran's I with label-based bio-conservation metrics is deliberately _not_ part of the plan.
That would treat the label-based score as the standard the label-free one must approximate: high
correlation makes it a redundant proxy, low correlation gives no way to say which is right.

## The analyses, in run order

The floor comes first. No absolute Moran's I is interpretable until you know what arbitrary genes reach on
the same graph at the same set size.

| Step                    | Question                                                          | Function                                                                                                    | Needs                                |
| ----------------------- | ----------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------- | ------------------------------------ |
| 1. Floor                | What value counts as no structure, at this set size?              | {meth}`~metricscape.genesets.GeneSetEvaluation.size_matched_floor`, {func}`~metricscape.genesets.floor_gap` | expression, one graph                |
| 2. Batch information    | Is the score batch-associated _before_ any integration?           | {meth}`~metricscape.genesets.GeneSetEvaluation.covariate_association`                                       | expression, batch, a fixed partition |
| 3. Graph comparison     | Does the value survive removal of batch structure from the graph? | {meth}`~metricscape.genesets.GeneSetEvaluation.compare_graphs`                                              | unintegrated and integrated graphs   |
| 4. Within batches       | Is the structure present inside every batch?                      | {func}`~metricscape.metrics.morans_i_by_group`                                                              | scores, batch, embedding             |
| 5. Gene-set sensitivity | Does changing the gene set change the model ranking?              | {func}`~metricscape.tl.rank_agreement`                                                                      | per-model score table                |
| 6. Stability            | Do differences exceed run-to-run noise?                           | {func}`~metricscape.tl.replicate_spread`                                                                    | replicate runs                       |

Steps 1 and 2 are properties of the gene set and the atlas; they need no integration model. Steps 3 to 6
use the benchmark's per-model output.

The [worked example](notebooks/morans_validation_demo.ipynb) runs every step on a simulated atlas where the
origin of each gene programme is known.

### 1. Floor

Random genes are not structureless. Averaging more genes suppresses gene-level noise and converges on the
generic expression axis, which tracks sequencing depth and is smooth on the graph, so the value random sets
reach rises with set size. Draw random sets from outside every signature, subsample each real set to the
same sizes, and read the **gap at matched size** as a percentile or z-score of the random draws, never as
a raw difference.

- A gap that persists across sizes means the set carries structure of its own.
- A gap that is large with few genes means a few genes carry the signal; a steady rise means it is spread
  thinly over the set.
- No gap means the set behaves like any set of its size, whatever its name.

### 2. Batch information in the score

Compute the association between each score and batch **within a partition held fixed across all models**,
such as the atlas annotation or clusters of one reference embedding, and compare it with random sets of the
same size. Report NMI: R² and AUC see only differences in the mean. Clustering each integration separately
would make the statistic depend on the model being judged.

This is one number per gene set and atlas, constant across models, so it belongs in its own table. A
signature with batch information is not necessarily an artefact: donor, disease and site are confounded
with batch by design (see [Interpreting metrics](metrics.md)).

### 3. Graph comparison

Compute each set's Moran's I on the unintegrated and the integrated graph, each against the floor _on that
graph_. Scores do not depend on the graph, so the gene sets and controls are scored once and every further
graph costs only the Moran's I computation, which makes it affordable to run on every model of a
benchmark.

- Above its floor on both graphs: the structure does not depend on batch structure in the graph.
- Falls to its floor once batch effects are removed: the signal was carried by them.

Across models, removing batch effects and over-correcting biology both lower Moran's I, so a trend over
models is ambiguous. The unintegrated-versus-integrated pair is the headline comparison.

### 4. Structure within batches

Rebuild the neighbour graph on each batch's cells from the same embedding and compute Moran's I per batch.
A value near the whole-atlas value in every batch means the structure is present within each of them; a
value that collapses means it is carried by differences between batches.

Do not slice the existing graph by batch. In a well-mixed embedding most edges cross batches, so slicing
leaves many cells without neighbours and the values degenerate. Slicing by cell type is usually safe; check
`frac_isolated` and `edge_weight_retained` in the output.

### 5. Gene-set sensitivity

Store each gene set's Moran's I as its own metric in the long score table, e.g.
`metric_id = "morans_i:<set>"`, and include expression-matched random sets as further rows. The rank
correlation of model rankings between gene sets then shows what the measure reads.

- Different gene sets give **different** rankings: the measure reads the gene set, which is the point of a
  directed label-free metric.
- All gene sets, random included, give the **same** ranking: the measure reports graph structure and the
  gene set is decorative.
- Real sets agree with each other but not with random sets: the measure responds to biological structure
  in general rather than to the named programme.

Sensitivity is wanted here, the opposite of step 6.

### 6. Stability

Rerun a fixed configuration with different seeds, and with different numbers of neighbours. The pooled
spread gives the smallest difference between two models worth interpreting; cite it beside every Moran's I
comparison. Passing is necessary, not sufficient: a measure that rewarded batch structure would be just as
stable as a good one.

## Answering a reviewer

Typical objections, and the analyses that answer them:

| Request                                                | Answered by                                                                                                                                                                                   | New compute      |
| ------------------------------------------------------ | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------- |
| Do the contested gene sets enter the aggregate at all? | Check the score table first; if the figure was misread, say so                                                                                                                                | none             |
| Ranking without the Moran's I terms                    | {func}`~metricscape.tl.leave_out_ranking` over all bio-conservation metrics, with the benchmark's own weighting as `aggregate`                                                                | none             |
| Study mixing in high-scoring gene sets                 | {func}`~metricscape.genesets.top_cluster_composition` on the existing clusters                                                                                                                | none             |
| Why doublet, RBC or platelet sets count as biology     | Steps 1 and 2                                                                                                                                                                                 | one scoring pass |
| kNN parameters                                         | A Methods sentence: number of neighbours, distance, representation and dimensionality, connectivities or binary kNN, row standardisation, and whether the same graph serves all graph metrics | none             |

Frame the leave-out analysis as robustness of the ranking to _any_ metric, not as a referendum on Moran's I.
Both outcomes help: a stable ranking makes the objection moot, a changed ranking shows the terms add
information the others do not.

The contested gene sets are not equivalent. A doublet score follows loading density per run and is not
biology under any reading. Haemoglobin, RBC and platelet genes mark real circulating cells, but scored over
the whole atlas they largely report ambient RNA, a property of sample processing. An interferon signature is
the hard case: a real programme that is also confounded with cohort and infection status, to be judged by
step 2 rather than conceded or dismissed.

## A workflow sketch

```python
import metricscape as ms

adata = ms.io.read_anndata("atlas.zarr")  # log-normalised X, batch, annotation, unintegrated graph
gene_sets = ms.io.read_gene_sets("gene_sets.yaml")
ev = ms.genesets.GeneSetEvaluation(adata, gene_sets, graph_key="connectivities")

floor = ev.size_matched_floor(n_random=50)  # 1. floor
gaps = ms.genesets.floor_gap(floor)
batch_info = ev.covariate_association("batch", partition_key="cell_type", n_random=50)  # 2.

for model in models:  # 3. reuses every score computed above
    adata.obsp[f"{model}_connectivities"] = load_graph(model)
graphs = ev.compare_graphs(["connectivities", *(f"{m}_connectivities" for m in models)], n_random=50)

ms.genesets.score_gene_sets(adata, gene_sets)  # 4. per batch, for one embedding
within = ms.metrics.morans_i_by_group(adata, [f"gene_score:{s}" for s in gene_sets], "batch", use_rep="X_scvi")

scores = ms.io.read_scores_yaml("benchmark_scores.yaml")  # 5., 6. and the reviewer requests
agreement = ms.tl.rank_agreement(scores[scores["metric_id"].str.startswith("morans_i")])
loo = ms.tl.leave_out_ranking(scores, groups={"morans_i": morans_metric_ids})
```

`load_graph`, `models` and `morans_metric_ids` stand for however your benchmark stores them.

## Designs considered and rejected

Each of these was tested before being dropped. The numbers come from simulated data unless noted.

**Correlation with label-based bio-conservation.** Rejected on principle, as above.

**Contrasting "biological" and "technical" gene sets.** Doublets, ambient-high, stressed and platelet cells
are real cell states that a good embedding _should_ separate, so a high value for a technical set fits
both the failure mode and correct behaviour. The contrast has no clean sign.

**Slicing the graph by batch.** In a well-mixed embedding about 5 % of edge weight survived, 26–42 % of
cells had no neighbours, values exceeded 1, and the spread between batches was 0.104 against 0.043 with a
rebuilt graph. Slicing by cell type kept all edges and isolated no cells. Hence step 4 rebuilds.

**Splitting Moran's I into within-batch and cross-batch edges.** Standardising the score within batch
collapsed the split from −0.43 to +0.03 for a score with biology and batch effect, and from −0.88 to 0.00
for a pure batch score, while leaving a clean score unchanged. The split measured the score's batch
association through the graph, which step 2 measures directly. It remains a diagnostic for when a near-zero
total hides large opposing parts.

**A fixed-size dilution series** (replacing part of a marker set with random genes). It was not monotone:
0.938 with no random genes, 0.877 at 40 % random, 0.950 at 100 %. Mixing two sources with different
structure gives a score less smooth than either. The subset curve of step 1 replaces it.

**R² or AUC as the batch-association statistic.** A score with equal means and four-fold different spread
between batches gave R² 0.017 and AUC 0.549, indistinguishable from nothing, while NMI gave 0.106.

## What this cannot establish

**Technical batch effect versus biology between studies.** Conditioning on a partition removes
composition differences, but no statistic computed from batch labels can tell a technical artefact from
donors, disease states or sites that genuinely differ between studies. The result is batch-_associated_
information.

**Large gene sets.** As a set grows its score converges on the generic expression axis, so the floor rises
and saturates and the measure loses discriminating power. On the PBMC example the mean of all genes scores
Moran's I 0.438, above three of the eight marker sets. Gene sets for conservation scoring should be
specific and small; a 10-gene set clearly above its floor is stronger evidence than a 150-gene set at the
same value.

**Scores built on the wrong matrix.** A score computed from raw counts tracks sequencing depth, which is as
smooth on the graph as a mid-ranking signature. Check which matrix was scored (see the
[gene-set evaluation notebook](notebooks/gene_set_evaluation.ipynb)).
