# Lean formalisation of the metric-axiom proofs

Lean 4 + Mathlib versions of the proofs in [`docs/metric_axioms_proofs.md`](../docs/metric_axioms_proofs.md).
Every ✓ in the theory table of the [metric axioms notebook](../docs/notebooks/metric_axioms.ipynb) refers to one of
the proofs L, B, P, I, S and H. Each is formalised here without `sorry`. The theorems depend only on Lean's standard axioms
(`propext`, `Classical.choice`, `Quot.sound`).

## Build

```bash
cd lean
lake exe cache get   # download prebuilt Mathlib (about 5 GB unpacked)
lake build
```

Toolchain `leanprover/lean4:v4.37.0-rc2`, Mathlib `v4.37.0-rc2` (pinned in `lake-manifest.json`).

## What is proven and what is modelled

The Lean code cannot run the Python implementations (scib-metrics, UMAP, igraph's Leiden). It proves the
mathematical steps of each proof. The link to the code is the same as in the Markdown proofs:

- **Modelled (read from the scib-metrics 0.6.3 source, not proven in Lean):** which inputs each metric reads,
  i.e. the table "What each metric reads". For example, "NMI is a function of the distance matrix and the
  cell types" or "LISI is a local score". These appear as the _form_ of a definition (`localScore`, `distScore`,
  `rowScore`, `gramScore`) or as a hypothesis (`IgnoresCellType`, `IgnoresBatch`).
- **Assumptions A2–A5** appear as hypotheses:
    - A3 (exact calibration): the uniqueness hypotheses `huniq` of `sigma_scale` and `beta_scale`.
    - A4 (deterministic Leiden): Leiden is a function of its weighted graph, so it enters through `distScore`.
    - A5 (enough cells per batch): the hypothesis `d ≤ n` of `ncomp_dup`.
    - A2 (general position): makes kNN lists functions of the views. That PCA scores are a function of the centred
      Gram matrix (up to sign) is stated in the `Isometry` docstring, not proven.
- **Proven:** everything else, in exact real arithmetic (A1).

## Map from proofs to theorems

| proof                                                           | file               | main theorems                                                                                                                                                                                                                                                                                                               |
| --------------------------------------------------------------- | ------------------ | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **L** label clones (iLISI, kBET, cell cycle)                    | `Dependency.lean`  | `labelClones_invariant`, `ignoresCellType_of_factor`                                                                                                                                                                                                                                                                        |
| **B** batch clones, IIA (NMI, ARI, cLISI)                       | `Dependency.lean`  | `batchClones_invariant`, `IIASetup.violation_eq_zero`                                                                                                                                                                                                                                                                       |
| **P** anonymity (cLISI, iLISI, kBET, BRAS, sBEE, cell cycle)    | `Anonymity.lean`   | `view_permute`, `localScore_permute`, `rowScore_permute`                                                                                                                                                                                                                                                                    |
| **I** isometry (NMI, ARI, cLISI, iLISI, kBET, sBEE, cell cycle) | `Isometry.lean`    | `distMatrix_isometry`, `localScore_isometry`, `distScore_isometry`, `centeredOn_isometry`, `gramScore_isometry`                                                                                                                                                                                                             |
| **S** scale (all eight)                                         | `Scale.lean`       | kNN: `knn_scale`; UMAP: `isRho_scale`, `sigma_scale`, `sigmaFloor_scale`, `umap_memberships_scale`; LISI: `beta_scale`, `simpson_scale`; BRAS: `cosDist_smul`, `localScore_cos_scale`; sBEE: `median_scale`, `medianRatio_scale`; cell cycle: `scatter_smul`, `eigen_smul`, `pcWeight_smul`, `rsq_smul`, `weightedR2_scale` |
| **H** homogeneity (cell cycle)                                  | `Homogeneity.lean` | `sum_dup`, `mean_dup`, `scatter_dup`, `eigen_dup`, `pcWeight_dup`, `isMinOn_dup`, `rsq_dup`, `ncomp_dup`                                                                                                                                                                                                                    |

`Basic.lean` defines the shared objects:

- `Dataset`: an embedding plus cell-type, batch and extra columns;
- the perturbations: `withCellType`, `withBatch`, `permute`, `mapEmb`;
- `view`: what one cell sees, the multiset of dissimilarities and labels of the other cells;
- `localScore`, a per-cell value aggregated over cells, and `distMatrix`.
