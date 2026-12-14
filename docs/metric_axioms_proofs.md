# Proofs: which axioms the integration metrics satisfy by construction

The [metric axioms notebook](notebooks/metric_axioms.ipynb) searches for **counterexamples** by simulation. A
simulation can refute an axiom but never confirm it. This page proves the cases that hold for **every** input:
a ✓ in the theory table of the notebook refers to one of the proofs below.

Every proof is also formalised in Lean 4 with Mathlib, in [`lean/`](https://github.com/lueckenlab/metricscape/tree/main/lean); the README there maps each
proof to its theorems and says which steps are modelled rather than proven.

Each proof is about the metric as the notebook computes it:

- **NMI, ARI:** `scib_metrics.nmi_ari_cluster_labels_leiden` (scib-metrics 0.6.3) on an exact kNN graph.
- **cLISI, iLISI:** `clisi_knn`, `ilisi_knn`.
- **kBET:** global `kbet`.
- **BRAS:** `bras` with cosine distance.
- **sBEE:** `sbee`.
- **Cell cycle:** the notebook's implementation of the scIB formula.

The kNN graph is exact (scikit-learn) and contains each cell as its own first neighbour. Each axiom is meant in
the form its check tests (see `metricscape.eval`).

## Assumptions

- **A1 Exact arithmetic.** No floating-point rounding.
- **A2 General position.**
    - No cell has two other cells at exactly the same distance, so every kNN list is unique, and so is its order by distance.
    - Within each batch, the covariance matrix of the embedding has distinct eigenvalues.

    Continuous data satisfy both with probability 1.
- **A3 Exact calibration.** The two kernels are calibrated exactly:
    - UMAP's bandwidths σᵢ, which weight the graph that Leiden clusters;
    - LISI's precisions βᵢ.

    Both are the exact roots of their calibration equations. The code stops a bisection at a tolerance of 1e-5,
    so in practice the results agree only up to that tolerance. A3 is only needed for scale invariance.
- **A4 Deterministic Leiden.** On the same weighted graph, with the same node order, igraph's Leiden returns
  the same partition. scib-metrics reseeds igraph's random number generator with 42 for every resolution.
- **A5 Enough cells per batch** (only for homogeneity of cell cycle). Every batch has at least as many cells as
  the embedding has dimensions.

## What each metric reads

The proofs rest on which inputs each implementation uses (read from the scib-metrics 0.6.3 source):

| metric     | embedding enters through                                                            | cell-type labels | batch labels | other                         |
| ---------- | ----------------------------------------------------------------------------------- | ---------------- | ------------ | ----------------------------- |
| NMI, ARI   | kNN indices and distances → UMAP connectivities → Leiden (10 resolutions, best NMI) | yes              | no           | –                             |
| cLISI      | kNN indices and distances → perplexity-calibrated Gaussian weights                  | yes              | no           | –                             |
| iLISI      | kNN indices and distances → perplexity-calibrated Gaussian weights                  | no               | yes          | –                             |
| kBET       | kNN indices only (χ² test of the neighbours' batch counts)                          | no               | yes          | –                             |
| BRAS       | cosine distances between all cells of one cell type                                 | yes              | yes          | –                             |
| sBEE       | kNN indices; Euclidean distances between cells of one cell type                     | yes              | yes          | –                             |
| cell cycle | PCA of the embedding within each batch, regressed on the S and G2M scores           | no               | yes          | uncorrected `X`, S/G2M scores |

## Proofs

### L: label clones for iLISI, kBET and cell cycle

The label-clone check splits one cell type into two labels at random. It leaves the embeddings, the batch
labels and every other column unchanged. iLISI, kBET and cell cycle do not read cell-type labels (table above),
so their inputs and therefore their scores are identical. ∎

### B: batch clones and IIA for NMI, ARI and cLISI

These metrics read only the embedding and the cell-type labels.

- **Batch clones** splits one batch into two batch labels at random. The candidate embeddings and the
  cell-type labels are unchanged, so every score is unchanged.
- **IIA** (biology version) compares two datasets in which the last cell type is either shared by all batches
  or present only in `batch_0`.
    - The simulator draws the biology, the cell cycle and the noise from random streams separate from the batch
      assignment. Both datasets therefore have the same batch-free data `X_true` and the same cell-type labels.
    - The two candidates are built from these two inputs alone: the oracle is `X_true`, and `merged` moves one
      cell type of the oracle onto another, using only `X_true` and the labels. So the candidates are identical too.
    - Hence both scores are equal in the two datasets, the gain of merging is the same, and the violation is 0.

    More generally: for a metric that does not read batch labels, which batches contain a cell type cannot
    change its judgement of fixed embeddings. ∎

### P: anonymity for cLISI, iLISI, kBET, BRAS, sBEE and cell cycle

Reordering the cells applies one permutation to the rows of the embedding and to all labels, so it only renames
the cells. Under A2, every cell has the same neighbours, in the same order, as before. Each metric is a
symmetric function of per-cell or per-group quantities that do not depend on the names:

- **LISI:** each cell's Simpson index depends on its neighbours' distances and labels. Its own entry is masked by
  comparing indices, which is preserved by renaming. The score is the median over cells.
- **kBET:** each cell's χ² statistic depends on its neighbours' batch counts and on the global batch
  proportions. The score is the share of accepted cells.
- **BRAS:** within each cell type, every cell's silhouette uses its mean cosine distances to the cells of its
  own batch and of the other batches. The score is the mean over the cells of a type, then the mean over types.
  Splitting the computation into chunks only partitions the sums.
- **sBEE:** each cell's Jensen-Shannon distance uses the first k neighbours in distance order, and its
  intra/inter ratio uses medians of distances within its group. The score averages per cell type and batch, then
  per cell type, then overall.
- **Cell cycle:** within each batch, PCA and least squares give the same components, scores and R² when the rows
  of the embedding, the uncorrected data and the S/G2M scores are permuted together. The final mean over batches
  does not depend on their order.

The integer codes of the labels (`pd.Categorical`) depend on the sorted label values, not on the cell order. All
scores are therefore unchanged. ∎

NMI and ARI are not covered: Leiden's result depends on the order of the nodes, and the notebook shows a
counterexample.

### I: isometry invariance for NMI, ARI, cLISI, iLISI, kBET, sBEE and cell cycle

An isometry maps each embedding row x to xQ + t, with Q orthogonal. It preserves all Euclidean distances.

- **kNN-based metrics:** the kNN indices and distances are identical.
    - NMI and ARI: the UMAP connectivities, and therefore the Leiden partitions, are identical (A4).
    - LISI, kBET: identical inputs.
    - sBEE: its intra/inter ratios are Euclidean distances, so they are unchanged.
- **Cell cycle:** the embedding enters only through PCA within each batch.
    - Centring removes t, and the centred data become X_c Q.
    - Their covariance Qᵀ C Q has the same eigenvalues as C, with eigenvectors Qᵀvⱼ.
    - The PC scores are X_c Q Qᵀvⱼ = X_c vⱼ, unique up to sign by A2. The sign changes neither R² nor the variance
      weights, and the number of components, min(50, min(n_b, d) − 1), is the same.
    - The uncorrected data used for "before" are not transformed.

So every score is unchanged. ∎

BRAS is not covered: cosine distance measures angles at the origin, so a translation changes it. The notebook
shows a counterexample.

### S: scale invariance for all eight metrics

Multiplying the embedding by c > 0 multiplies every distance by c and keeps every kNN list and its order.

- **kBET:** reads only kNN indices, so it is unchanged.
- **NMI, ARI:** UMAP builds each cell's memberships exp(−max(0, dᵢⱼ − ρᵢ)/σᵢ) from three ingredients:
    - ρᵢ is the distance to the nearest neighbour at a non-zero distance, so it scales by c;
    - σᵢ is the unique root of Σⱼ exp(−max(0, dᵢⱼ − ρᵢ)/σᵢ) = log₂ k, which also scales by c (substitute σᵢ = cσ′ᵢ);
    - the lower bound on σᵢ (10⁻³ times a mean distance) scales by c.

    So every membership, the symmetrised graph and the Leiden partitions are unchanged (A3, A4).
- **LISI:** the neighbour weights are pⱼ ∝ exp(−β dⱼ), and the entropy H depends only on the products β dⱼ.
  The root of H(β) = log(perplexity) scales by 1/c, which leaves pⱼ and the Simpson index unchanged (A3).
- **sBEE:** the intra/inter distance ratio is unchanged, and so is its test for zero distances. The
  Jensen-Shannon component reads only kNN indices.
- **BRAS:** the cosine distance between cx and cy equals that between x and y for c > 0.
- **Cell cycle:** PC variances scale by c², which leaves the weights varⱼ / Σ var unchanged. PC scores scale by c,
  which leaves R² unchanged. The uncorrected data used for "before" are not scaled.

So every score is unchanged. ∎

### H: homogeneity for cell cycle

The homogeneity check copies every cell, including all its labels and scores, the same number of times m. Take
one batch with n_b cells.

- **PCA:** the mean is unchanged and the scatter matrix is multiplied by m. Hence:
    - the principal directions are unchanged, and so are the weights varⱼ / Σ var, which a common factor does not change;
    - the PC scores are the old scores, each repeated m times.
- **Regression:** the least-squares normal equations are multiplied by m, so the regression coefficients are
  unchanged. Both the residual and the total sum of squares are multiplied by m, so R² is unchanged.
- **Number of components:** min(50, min(n_b, d) − 1) does not change, because n_b ≥ d (A5).

This holds for the uncorrected data ("before") and for the embedding ("after"). Hence every per-batch score,
and their mean, is unchanged. The check's weak version (the ranking stays) follows from this strong
invariance. ∎

## What is not proven

Every other cell of the table is either refuted by a counterexample or open: neither a counterexample was found
nor a proof given. An open cell is not evidence that the metric satisfies the axiom. The counterexamples come
from a finite set of simulations (the notebook's random scenarios), so more or different scenarios could refute
further cells.
