/-
Copyright (c) 2026 metricscape contributors. Released under the MIT license.

# Datasets, views and perturbations

The objects the proofs in `docs/metric_axioms_proofs.md` talk about.

* A `Dataset` assigns every cell (a finite type `ι`) an embedding vector in `E`, a cell-type label in `L`, a
  batch label in `B` and further columns in `X` (the uncorrected data and the S/G2M scores of cell cycle).
* The perturbations are the ones `metricscape.eval` applies: relabelling one column (label or batch clones),
  reordering the cells (anonymity), mapping the embedding (isometry, scale) and copying every cell (homogeneity).
* `view δ D i` is what a neighbourhood metric "sees" from cell `i`: the multiset of dissimilarities to all other
  cells together with their labels. A kNN list, Gaussian neighbour weights, a silhouette or a χ² statistic of
  cell `i` are all functions of this multiset and of cell `i`'s own labels.
-/
import Mathlib

namespace MetricAxioms

open Finset

variable {ι E L B X : Type*}

/-- A dataset: per cell an embedding vector and three label columns. -/
structure Dataset (ι E L B X : Type*) where
  /-- The embedding that is scored. -/
  emb : ι → E
  /-- Cell-type labels. -/
  cellType : ι → L
  /-- Batch labels. -/
  batch : ι → B
  /-- Further columns read by some metrics (uncorrected data, S/G2M scores). -/
  extra : ι → X

namespace Dataset

/-- Replace the cell-type column (the label-clone check splits one type into two labels). -/
def withCellType (D : Dataset ι E L B X) (c : ι → L) : Dataset ι E L B X := { D with cellType := c }

/-- Replace the batch column (the batch-clone check splits one batch into two labels). -/
def withBatch (D : Dataset ι E L B X) (b : ι → B) : Dataset ι E L B X := { D with batch := b }

/-- Reorder the cells: cell `i` of the result is cell `σ i` of `D`. Every column is permuted together. -/
def permute (σ : Equiv.Perm ι) (D : Dataset ι E L B X) : Dataset ι E L B X :=
  ⟨D.emb ∘ σ, D.cellType ∘ σ, D.batch ∘ σ, D.extra ∘ σ⟩

/-- Apply a map to every embedding vector (isometries and rescalings); the labels are unchanged. -/
def mapEmb {E' : Type*} (f : E → E') (D : Dataset ι E L B X) : Dataset ι E' L B X :=
  ⟨f ∘ D.emb, D.cellType, D.batch, D.extra⟩

/-- The labels of cell `i`. -/
def labels (D : Dataset ι E L B X) (i : ι) : L × B × X := (D.cellType i, D.batch i, D.extra i)

end Dataset

variable [Fintype ι] [DecidableEq ι]

/-- What cell `i` sees: for every other cell `j`, the dissimilarity `δ (emb i) (emb j)` and the labels of `j`. -/
def view (δ : E → E → ℝ) (D : Dataset ι E L B X) (i : ι) : Multiset (ℝ × L × B × X) :=
  ((univ.erase i).val).map fun j => (δ (D.emb i) (D.emb j), D.labels j)

/-- The labels of all cells, as a multiset (global quantities such as batch proportions read only these). -/
def labelCounts (D : Dataset ι E L B X) : Multiset (L × B × X) :=
  univ.val.map D.labels

/-- A *local* score: every cell gets a value `Φ` from its own labels, its view and the global label counts;
the score is any function `agg` of the multiset of these values (a mean, a median, a share of accepted
cells, a mean over groups, ...). LISI, kBET, BRAS and sBEE have this form. -/
def localScore {V : Type*} (δ : E → E → ℝ) (Φ : L × B × X → Multiset (ℝ × L × B × X) → Multiset (L × B × X) → V)
    (agg : Multiset V → ℝ) (D : Dataset ι E L B X) : ℝ :=
  agg (univ.val.map fun i => Φ (D.labels i) (view δ D i) (labelCounts D))

/-- The matrix of pairwise dissimilarities. kNN graphs, UMAP connectivities and the Leiden partitions built
from them are functions of it. -/
def distMatrix (δ : E → E → ℝ) (D : Dataset ι E L B X) : ι → ι → ℝ :=
  fun i j => δ (D.emb i) (D.emb j)

end MetricAxioms
