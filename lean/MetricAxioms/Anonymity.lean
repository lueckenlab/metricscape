/-
Copyright (c) 2026 metricscape contributors. Released under the MIT license.

# Proof P: anonymity for cLISI, iLISI, kBET, BRAS, sBEE and cell cycle

Reordering the cells applies one permutation `σ` to every column. We show:

* `view_permute`: cell `i` of the reordered dataset sees exactly what cell `σ i` saw before.
* `localScore_permute`: hence every *local* score is unchanged. LISI (Simpson index of perplexity-calibrated
  Gaussian weights on the kNN list, median over cells), kBET (χ² test of the kNN batch counts against the global
  batch proportions, share of accepted cells), BRAS (silhouette from mean cosine distances to the cells of the
  same type, mean over cells then types) and sBEE (Jensen–Shannon distance of the kNN batch counts and medians
  of within-group distances, nested means) all have this form: each cell's value depends on its own labels, on
  the multiset of (distance, labels) of the other cells and on the global label counts, and the score is a
  function of the multiset of cell values.
* `rowScore_permute`: cell cycle runs PCA and least squares within each batch on the rows
  (embedding, uncorrected data, S/G2M scores). Both depend on the rows only through their multiset (sums over
  cells), so the score is unchanged.

Under assumption A2 (no distance ties) the kNN list of a cell is a function of its view; without A2 the
implementation breaks ties by index, which is why NMI and ARI (Leiden visits nodes in index order) are *not*
covered — the notebook has a counterexample for them.
-/
import MetricAxioms.Basic

set_option linter.unusedSectionVars false

namespace MetricAxioms

open Finset

variable {ι E L B X : Type*} [Fintype ι] [DecidableEq ι]

@[simp] theorem labels_permute (σ : Equiv.Perm ι) (D : Dataset ι E L B X) (j : ι) :
    (D.permute σ).labels j = D.labels (σ j) := rfl

/-- Removing cell `i` and then renaming by `σ` is removing `σ i`. -/
theorem erase_val_map_perm (σ : Equiv.Perm ι) (i : ι) :
    ((univ.erase i).val).map σ = (univ.erase (σ i)).val := by
  have h : (univ.erase i).map σ.toEmbedding = univ.erase (σ i) := by
    rw [Finset.map_erase, Finset.map_univ_equiv]
    rfl
  have h' := congrArg Finset.val h
  rwa [Finset.map_val, Equiv.coe_toEmbedding] at h'

/-- Cell `i` of the reordered dataset sees what cell `σ i` saw. -/
theorem view_permute (δ : E → E → ℝ) (σ : Equiv.Perm ι) (D : Dataset ι E L B X) (i : ι) :
    view δ (D.permute σ) i = view δ D (σ i) := by
  have : (fun j => (δ ((D.permute σ).emb i) ((D.permute σ).emb j), (D.permute σ).labels j))
      = (fun j => (δ (D.emb (σ i)) (D.emb j), D.labels j)) ∘ σ := rfl
  rw [view, this, ← Multiset.map_map, erase_val_map_perm]
  rfl

/-- The multiset of all labels does not depend on the order of the cells. -/
theorem labelCounts_permute (σ : Equiv.Perm ι) (D : Dataset ι E L B X) :
    labelCounts (D.permute σ) = labelCounts D := by
  have : (D.permute σ).labels = D.labels ∘ σ := rfl
  rw [labelCounts, this, ← Multiset.map_map, Multiset.map_univ_val_equiv]
  rfl

/-- The multiset of any per-cell quantity is unchanged by renaming the cells. -/
theorem map_univ_perm {V : Type*} (σ : Equiv.Perm ι) (f : ι → V) :
    (univ.val.map (f ∘ σ)) = univ.val.map f := by
  rw [← Multiset.map_map, Multiset.map_univ_val_equiv]

/-- **Proof P (neighbourhood metrics).** Every local score — LISI, kBET, BRAS, sBEE — is unchanged by
reordering the cells, for any dissimilarity `δ` (Euclidean for LISI, kBET, sBEE; cosine for BRAS). -/
theorem localScore_permute {V : Type*} (δ : E → E → ℝ)
    (Φ : L × B × X → Multiset (ℝ × L × B × X) → Multiset (L × B × X) → V) (agg : Multiset V → ℝ)
    (σ : Equiv.Perm ι) (D : Dataset ι E L B X) :
    localScore δ Φ agg (D.permute σ) = localScore δ Φ agg D := by
  unfold localScore
  rw [labelCounts_permute]
  have : (fun i => Φ ((D.permute σ).labels i) (view δ (D.permute σ) i) (labelCounts D))
      = (fun i => Φ (D.labels i) (view δ D i) (labelCounts D)) ∘ σ := by
    funext i
    simp [view_permute]
  rw [this, map_univ_perm]

/-- A score computed from the rows of the dataset as a multiset (cell cycle: PCA and least squares within each
batch use sums over the rows only). -/
def rowScore (G : Multiset (E × L × B × X) → ℝ) (D : Dataset ι E L B X) : ℝ :=
  G (univ.val.map fun i => (D.emb i, D.labels i))

/-- **Proof P (cell cycle).** A score that reads the rows only as a multiset is unchanged by reordering. -/
theorem rowScore_permute (G : Multiset (E × L × B × X) → ℝ) (σ : Equiv.Perm ι) (D : Dataset ι E L B X) :
    rowScore G (D.permute σ) = rowScore G D := by
  unfold rowScore
  exact congrArg G (map_univ_perm σ fun i => (D.emb i, D.labels i))

/-- Sums over cells — the building block of means, covariance matrices and least-squares normal equations —
are unchanged by reordering. -/
theorem sum_permute {M : Type*} [AddCommMonoid M] (σ : Equiv.Perm ι) (f : ι → M) :
    ∑ i, f (σ i) = ∑ i, f i :=
  Equiv.sum_comp σ f

end MetricAxioms
