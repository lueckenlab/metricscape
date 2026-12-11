/-
Copyright (c) 2026 metricscape contributors. Released under the MIT license.

# Proof I: isometry invariance for NMI, ARI, cLISI, iLISI, kBET, sBEE and cell cycle

An isometry maps every embedding vector `x` to `f x = L x + t` with `L` a linear isometry (orthogonal `Q`).

* **kNN-based metrics.** `distMatrix_isometry`: all Euclidean distances are unchanged. NMI and ARI (UMAP
  connectivities → Leiden, deterministic by A4), LISI, kBET and sBEE are functions of the distance matrix and
  the labels (`distScore_isometry`); the local ones also follow from `localScore_isometry`.
* **Cell cycle.** The embedding enters only through PCA within each batch. PCA of the centred rows `X_c` is
  determined by the centred Gram matrix `X_c X_cᵀ`: with `X_c = U S Vᵀ`, the PC scores are the columns of `U S`
  (eigenvectors of `X_c X_cᵀ`, unique up to sign by A2) and the PC variances are its eigenvalues over `n − 1`.
  The sign changes neither R² nor the variance weights. `gramOn_isometry` shows that centring removes the
  translation and `L` preserves inner products, so this Gram matrix — and the score — is unchanged.

BRAS is not covered: cosine distance measures angles at the origin, which a translation changes.
-/
import MetricAxioms.Basic

set_option linter.unusedSectionVars false

namespace MetricAxioms

open Finset

variable {ι L B X : Type*} [Fintype ι] [DecidableEq ι]
variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- An isometry preserves the distance matrix. -/
theorem distMatrix_isometry (f : E →ᵃⁱ[ℝ] E) (D : Dataset ι E L B X) :
    distMatrix dist (D.mapEmb f) = distMatrix dist D := by
  funext i j
  simp [distMatrix, Dataset.mapEmb]

/-- An isometry preserves every cell's view. -/
theorem view_isometry (f : E →ᵃⁱ[ℝ] E) (D : Dataset ι E L B X) (i : ι) :
    view dist (D.mapEmb f) i = view dist D i := by
  simp [view, Dataset.mapEmb, Dataset.labels]

/-- **Proof I (LISI, kBET, sBEE).** Local scores built on Euclidean distances are isometry invariant. -/
theorem localScore_isometry {V : Type*}
    (Φ : L × B × X → Multiset (ℝ × L × B × X) → Multiset (L × B × X) → V) (agg : Multiset V → ℝ)
    (f : E →ᵃⁱ[ℝ] E) (D : Dataset ι E L B X) :
    localScore dist Φ agg (D.mapEmb f) = localScore dist Φ agg D := by
  simp only [localScore, view_isometry]
  rfl

/-- **Proof I (NMI, ARI and every kNN-graph metric).** A score that reads the embedding only through the
distance matrix — kNN indices and distances, UMAP connectivities, the Leiden partitions (deterministic by A4) —
is isometry invariant. -/
theorem distScore_isometry (F : (ι → ι → ℝ) → (ι → L × B × X) → ℝ) (f : E →ᵃⁱ[ℝ] E)
    (D : Dataset ι E L B X) :
    F (distMatrix dist (D.mapEmb f)) (D.mapEmb f).labels = F (distMatrix dist D) D.labels := by
  rw [distMatrix_isometry]
  rfl

/-! ### Cell cycle: the centred Gram matrix within a batch -/

/-- The rows of `x` over the cells `s` (one batch), centred at their mean: `x i − mean_s x`, written as
`(1/|s|) ∑_{j ∈ s} (x i − x j)`. -/
noncomputable def centeredOn (s : Finset ι) (x : ι → E) (i : ι) : E :=
  ((s.card : ℝ)⁻¹) • ∑ j ∈ s, (x i - x j)

/-- `centeredOn` is the usual centring at the mean. -/
theorem centeredOn_eq (s : Finset ι) (hs : s.Nonempty) (x : ι → E) (i : ι) :
    centeredOn s x i = x i - ((s.card : ℝ)⁻¹) • ∑ j ∈ s, x j := by
  have hc : (s.card : ℝ) ≠ 0 := by exact_mod_cast hs.card_pos.ne'
  rw [centeredOn, Finset.sum_sub_distrib, Finset.sum_const, smul_sub, ← Nat.cast_smul_eq_nsmul ℝ, smul_smul,
    inv_mul_cancel₀ hc, one_smul]

/-- The centred Gram matrix of the cells `s`: `X_c X_cᵀ`. PCA within the batch is a function of it. -/
noncomputable def gramOn (s : Finset ι) (x : ι → E) : ι → ι → ℝ :=
  fun i j => inner ℝ (centeredOn s x i) (centeredOn s x j)

/-- Centring removes the translation: the centred rows of `f ∘ x` are the linear part applied to the centred
rows of `x`. -/
theorem centeredOn_isometry (f : E →ᵃⁱ[ℝ] E) (s : Finset ι) (x : ι → E) (i : ι) :
    centeredOn s (f ∘ x) i = f.linearIsometry (centeredOn s x i) := by
  simp only [centeredOn, Function.comp_apply, map_smul, map_sum]
  congr 1
  refine Finset.sum_congr rfl fun j _ => ?_
  rw [← vsub_eq_sub, ← vsub_eq_sub, f.map_vsub]

/-- **Proof I (cell cycle).** An isometry leaves the centred Gram matrix of every batch unchanged. -/
theorem gramOn_isometry (f : E →ᵃⁱ[ℝ] E) (s : Finset ι) (x : ι → E) :
    gramOn s (f ∘ x) = gramOn s x := by
  funext i j
  simp only [gramOn, centeredOn_isometry, LinearIsometry.inner_map_map]

/-- A cell-cycle-type score: within each batch, a function of the centred Gram matrix of the embedding
(PCA), together with the labels and extra columns (uncorrected data, S/G2M scores) that are not transformed. -/
noncomputable def gramScore [DecidableEq B] (G : (B → ι → ι → ℝ) → (ι → L × B × X) → ℝ)
    (D : Dataset ι E L B X) : ℝ :=
  G (fun b => gramOn (univ.filter fun i => D.batch i = b) D.emb) D.labels

/-- **Proof I (cell cycle), final form.** -/
theorem gramScore_isometry [DecidableEq B] (G : (B → ι → ι → ℝ) → (ι → L × B × X) → ℝ)
    (f : E →ᵃⁱ[ℝ] E) (D : Dataset ι E L B X) :
    gramScore G (D.mapEmb f) = gramScore G D := by
  simp only [gramScore, Dataset.mapEmb]
  simp_rw [gramOn_isometry]
  rfl

end MetricAxioms
