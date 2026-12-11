/-
Copyright (c) 2026 metricscape contributors. Released under the MIT license.

# Proof S: scale invariance for all eight metrics

Multiplying the embedding by `c > 0` multiplies every Euclidean distance by `c`.

* **kNN lists** (`rank_scale`, `knn_scale`): the order of the distances, hence every kNN list, is unchanged.
  kBET reads only kNN indices.
* **UMAP** (NMI, ARI): `isRho_scale` — the distance `ρ` to the nearest neighbour at non-zero distance scales by
  `c`; `umapSum_scale` + `sigma_scale` — the calibrated bandwidth `σ` scales by `c` (it is the unique root, A3);
  `sigmaFloor_scale` — so does its lower bound; `umapW_scale` — hence every membership, the graph and the Leiden
  partitions (A4) are unchanged.
* **LISI** (cLISI, iLISI): `lisiP_scale` + `beta_scale` — the precision `β` scales by `1/c`, the neighbour
  weights, the entropy and the Simpson index are unchanged.
* **sBEE**: `medianRatio_scale` — the ratio of two medians of distances is unchanged; its Jensen–Shannon part
  reads kNN indices only.
* **BRAS**: `cosDist_smul` — cosine distance is unchanged for `c > 0`, hence every view and the local score.
* **Cell cycle**: `scatter_smul` + `eigen_smul` — the within-batch covariance scales by `c²`, so the principal
  directions are unchanged, the PC variances scale by `c²` and the PC scores by `c`; `pcWeight_smul` and
  `rsq_smul` — the variance weights and the R² of every PC score are unchanged (`weightedR2_scale`). The
  uncorrected data used for "before" are not scaled.
-/
import MetricAxioms.Basic

set_option linter.unusedSectionVars false

namespace MetricAxioms

open Finset Real

variable {c : ℝ}

theorem mul_lt_mul_iff_of_pos (hc : 0 < c) {a b : ℝ} : c * a < c * b ↔ a < b :=
  ⟨fun h => lt_of_mul_lt_mul_left h hc.le, fun h => mul_lt_mul_of_pos_left h hc⟩

/-! ### kNN lists -/

section knn

variable {ι : Type*} [Fintype ι]

/-- The number of cells closer to `i` than `j`. The kNN list of `i` is `{j | rank d i j < k}`, in this order. -/
noncomputable def rank (d : ι → ι → ℝ) (i j : ι) : ℕ := (univ.filter fun l => d i l < d i j).card

theorem rank_scale (hc : 0 < c) (d : ι → ι → ℝ) (i j : ι) :
    rank (fun a b => c * d a b) i j = rank d i j := by
  simp only [rank, mul_lt_mul_iff_of_pos hc]

/-- The `k` nearest neighbours of `i`. -/
noncomputable def knn (d : ι → ι → ℝ) (k : ℕ) (i : ι) : Finset ι := univ.filter fun j => rank d i j < k

theorem knn_scale (hc : 0 < c) (d : ι → ι → ℝ) (k : ℕ) (i : ι) :
    knn (fun a b => c * d a b) k i = knn d k i := by
  simp only [knn, rank_scale hc]

end knn

/-! ### UMAP connectivities (NMI, ARI) -/

section umap

variable {k : ℕ}

/-- UMAP membership of a neighbour at distance `d`: `exp(−max(0, d − ρ)/σ)`. -/
noncomputable def umapW (ρ σ d : ℝ) : ℝ := exp (-(max 0 (d - ρ)) / σ)

theorem umapW_scale (hc : 0 < c) (ρ σ d : ℝ) : umapW (c * ρ) (c * σ) (c * d) = umapW ρ σ d := by
  unfold umapW
  have h : max 0 (c * d - c * ρ) = c * max 0 (d - ρ) := by
    rw [← mul_sub, mul_max_of_nonneg _ _ hc.le, mul_zero]
  rw [h, neg_div, neg_div, mul_div_mul_left _ _ hc.ne']

/-- `ρ` is the distance to the nearest neighbour at a non-zero distance. -/
def IsRho (d : Fin k → ℝ) (ρ : ℝ) : Prop := (∃ j, 0 < d j ∧ d j = ρ) ∧ ∀ j, 0 < d j → ρ ≤ d j

theorem isRho_scale (hc : 0 < c) {d : Fin k → ℝ} {ρ : ℝ} (h : IsRho d ρ) :
    IsRho (fun j => c * d j) (c * ρ) := by
  obtain ⟨⟨j, hj, rfl⟩, hmin⟩ := h
  refine ⟨⟨j, mul_pos hc hj, rfl⟩, fun l hl => ?_⟩
  have hl' : 0 < d l := pos_of_mul_pos_right hl hc.le
  exact mul_le_mul_of_nonneg_left (hmin l hl') hc.le

/-- The sum the bandwidth `σ` is calibrated on: `∑ⱼ exp(−max(0, dⱼ − ρ)/σ) = log₂ k`. -/
noncomputable def umapSum (ρ σ : ℝ) (d : Fin k → ℝ) : ℝ := ∑ j, umapW ρ σ (d j)

theorem umapSum_scale (hc : 0 < c) (ρ σ : ℝ) (d : Fin k → ℝ) :
    umapSum (c * ρ) (c * σ) (fun j => c * d j) = umapSum ρ σ d := by
  simp only [umapSum, umapW_scale hc]

/-- **σ scales by `c`.** If `σ` solves the calibration for `d` and `σ'` is the unique positive solution for the
scaled distances (A3), then `σ' = c σ`. -/
theorem sigma_scale (hc : 0 < c) {ρ σ σ' t : ℝ} {d : Fin k → ℝ} (hσ : 0 < σ) (hroot : umapSum ρ σ d = t)
    (huniq : ∀ τ, 0 < τ → umapSum (c * ρ) τ (fun j => c * d j) = t → τ = σ') : σ' = c * σ :=
  (huniq (c * σ) (mul_pos hc hσ) (by rw [umapSum_scale hc, hroot])).symm

/-- The lower bound `max(σ, ε · mean distance)` scales by `c` as well. -/
theorem sigmaFloor_scale (hc : 0 < c) (σ ε m : ℝ) : max (c * σ) (ε * (c * m)) = c * max σ (ε * m) := by
  rw [mul_max_of_nonneg _ _ hc.le, mul_left_comm]

/-- **Proof S (NMI, ARI).** With `ρ` and `σ` scaled by `c`, every membership of the scaled distances equals the
original one, so the symmetrised graph and the Leiden partitions (A4) are unchanged. -/
theorem umap_memberships_scale (hc : 0 < c) {ρ σ σ' t : ℝ} {d : Fin k → ℝ} (hσ : 0 < σ)
    (hroot : umapSum ρ σ d = t)
    (huniq : ∀ τ, 0 < τ → umapSum (c * ρ) τ (fun j => c * d j) = t → τ = σ') (j : Fin k) :
    umapW (c * ρ) σ' (c * d j) = umapW ρ σ (d j) := by
  rw [sigma_scale hc hσ hroot huniq, umapW_scale hc]

end umap

/-! ### LISI (cLISI, iLISI) -/

section lisi

variable {k : ℕ} {L : Type*} [DecidableEq L]

/-- Perplexity-calibrated Gaussian weights of the kNN list: `pⱼ ∝ exp(−β dⱼ)`. -/
noncomputable def lisiP (β : ℝ) (d : Fin k → ℝ) (j : Fin k) : ℝ :=
  exp (-(β * d j)) / ∑ l, exp (-(β * d l))

theorem lisiP_scale (hc : c ≠ 0) (β : ℝ) (d : Fin k → ℝ) :
    lisiP (β / c) (fun j => c * d j) = lisiP β d := by
  have h : ∀ x : ℝ, β / c * (c * x) = β * x := fun x => by field_simp
  funext j
  simp only [lisiP, h]

/-- Entropy of the weights; `β` is calibrated so that it equals `log(perplexity)`. -/
noncomputable def lisiEntropy (β : ℝ) (d : Fin k → ℝ) : ℝ := -∑ j, lisiP β d j * log (lisiP β d j)

theorem lisiEntropy_scale (hc : c ≠ 0) (β : ℝ) (d : Fin k → ℝ) :
    lisiEntropy (β / c) (fun j => c * d j) = lisiEntropy β d := by
  simp only [lisiEntropy, lisiP_scale hc]

/-- **β scales by `1/c`.** If `β` solves the calibration for `d` and `β'` is the unique solution for the scaled
distances (A3), then `β' = β / c`. -/
theorem beta_scale (hc : c ≠ 0) {β β' t : ℝ} {d : Fin k → ℝ} (hroot : lisiEntropy β d = t)
    (huniq : ∀ τ, lisiEntropy τ (fun j => c * d j) = t → τ = β') : β' = β / c :=
  (huniq (β / c) (by rw [lisiEntropy_scale hc, hroot])).symm

/-- Simpson index of the neighbours' labels: the probability that two weighted neighbours share a label.
LISI is its inverse. -/
noncomputable def simpson (β : ℝ) (d : Fin k → ℝ) (lab : Fin k → L) : ℝ :=
  ∑ j, ∑ j', if lab j = lab j' then lisiP β d j * lisiP β d j' else 0

/-- **Proof S (LISI).** With the recalibrated `β' = β / c`, the Simpson index is unchanged. -/
theorem simpson_scale (hc : c ≠ 0) {β β' t : ℝ} {d : Fin k → ℝ} (hroot : lisiEntropy β d = t)
    (huniq : ∀ τ, lisiEntropy τ (fun j => c * d j) = t → τ = β') (lab : Fin k → L) :
    simpson β' (fun j => c * d j) lab = simpson β d lab := by
  rw [beta_scale hc hroot huniq]
  simp only [simpson, lisiP_scale hc]

end lisi

/-! ### BRAS: cosine distance -/

section cosine

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- Cosine distance `1 − ⟪x, y⟫ / (‖x‖ ‖y‖)`. -/
noncomputable def cosDist (x y : E) : ℝ := 1 - inner ℝ x y / (‖x‖ * ‖y‖)

theorem cosDist_smul (hc : 0 < c) (x y : E) : cosDist (c • x) (c • y) = cosDist x y := by
  simp only [cosDist, real_inner_smul_left, real_inner_smul_right, norm_smul, Real.norm_eq_abs,
    abs_of_pos hc]
  rw [show c * (c * inner ℝ x y) = (c * c) * inner ℝ x y by ring,
    show c * ‖x‖ * (c * ‖y‖) = (c * c) * (‖x‖ * ‖y‖) by ring,
    mul_div_mul_left _ _ (mul_pos hc hc).ne']

variable {ι L B X : Type*} [Fintype ι] [DecidableEq ι]

/-- **Proof S (BRAS).** Every view in cosine distance, hence every local score built on it, is unchanged. -/
theorem localScore_cos_scale {V : Type*} (hc : 0 < c)
    (Φ : L × B × X → Multiset (ℝ × L × B × X) → Multiset (L × B × X) → V) (agg : Multiset V → ℝ)
    (D : Dataset ι E L B X) :
    localScore cosDist Φ agg (D.mapEmb (c • ·)) = localScore cosDist Φ agg D := by
  simp only [localScore, view, Dataset.mapEmb, Function.comp_apply, cosDist_smul hc]
  rfl

/-- Euclidean distances scale by `c`, so kNN lists (`knn_scale`) and the UMAP/LISI inputs above apply. -/
theorem distMatrix_scale (hc : 0 < c) (D : Dataset ι E L B X) :
    distMatrix dist (D.mapEmb (c • ·)) = fun i j => c * distMatrix dist D i j := by
  funext i j
  simp [distMatrix, Dataset.mapEmb, dist_smul₀, Real.norm_eq_abs, abs_of_pos hc]

end cosine

/-! ### sBEE: ratios of medians -/

section median

/-- The median of a multiset of reals (mean of the two middle values; NumPy's convention). -/
noncomputable def median (s : Multiset ℝ) : ℝ :=
  ((s.sort (· ≤ ·)).getD (((s.sort (· ≤ ·)).length - 1) / 2) 0 +
    (s.sort (· ≤ ·)).getD ((s.sort (· ≤ ·)).length / 2) 0) / 2

theorem sort_map_mul (hc : 0 < c) (s : Multiset ℝ) :
    (s.map (c * ·)).sort (· ≤ ·) = (s.sort (· ≤ ·)).map (c * ·) := by
  apply List.Perm.eq_of_sortedLE
  · rw [List.sortedLE_iff_pairwise]
    exact Multiset.pairwise_sort _ _
  · rw [List.sortedLE_iff_pairwise, List.pairwise_map]
    exact (Multiset.pairwise_sort s _).imp fun h => mul_le_mul_of_nonneg_left h hc.le
  · rw [← Multiset.coe_eq_coe, Multiset.sort_eq, ← Multiset.map_coe, Multiset.sort_eq]

theorem getD_map_mul (l : List ℝ) (n : ℕ) : (l.map (c * ·)).getD n 0 = c * l.getD n 0 := by
  simp only [List.getD_eq_getElem?_getD, List.getElem?_map]
  cases l[n]? <;> simp

theorem median_scale (hc : 0 < c) (s : Multiset ℝ) : median (s.map (c * ·)) = c * median s := by
  simp only [median, sort_map_mul hc, List.length_map, getD_map_mul]
  ring

/-- **Proof S (sBEE).** The intra/inter ratio of median distances is unchanged. -/
theorem medianRatio_scale (hc : 0 < c) (a b : Multiset ℝ) :
    median (a.map (c * ·)) / median (b.map (c * ·)) = median a / median b := by
  rw [median_scale hc, median_scale hc, mul_div_mul_left _ _ hc.ne']

end median

/-! ### Cell cycle: PCA and R² -/

section cellcycle

/-- Covariance scaling: the scatter matrix `∑ᵢ xᵢ xᵢᵀ` of the (centred) rows scales by `c²`. -/
theorem scatter_smul {ι n : Type*} [Fintype ι] (x : ι → n → ℝ) :
    ∑ i, Matrix.vecMulVec (c • x i) (c • x i) = (c * c) • ∑ i, Matrix.vecMulVec (x i) (x i) := by
  rw [Finset.smul_sum]
  refine Finset.sum_congr rfl fun i _ => ?_
  ext a b
  simp [Matrix.vecMulVec_apply]
  ring

/-- Eigenvectors of `a • C` are those of `C`, with eigenvalues multiplied by `a ≠ 0`: the principal directions
are unchanged by scaling (`a = c²`) and by copying cells (`a = m`, proof H). -/
theorem eigen_smul {n : Type*} [Fintype n] {a : ℝ} (ha : a ≠ 0) (C : Matrix n n ℝ) (v : n → ℝ) (μ : ℝ) :
    (a • C).mulVec v = (a * μ) • v ↔ C.mulVec v = μ • v := by
  rw [Matrix.smul_mulVec, mul_smul]
  exact (smul_right_injective _ ha).eq_iff

/-- The PC scores `X_c v` scale by `c`. -/
theorem pcScore_smul {ι n : Type*} [Fintype n] (Xc : Matrix ι n ℝ) (v : n → ℝ) :
    (c • Xc).mulVec v = c • Xc.mulVec v :=
  Matrix.smul_mulVec c Xc v

/-- Weight of PC `j`: its share of the total variance. -/
noncomputable def pcWeight {m : ℕ} (var : Fin m → ℝ) (j : Fin m) : ℝ := var j / ∑ l, var l

theorem pcWeight_smul {m : ℕ} {a : ℝ} (ha : a ≠ 0) (var : Fin m → ℝ) :
    pcWeight (fun l => a * var l) = pcWeight var := by
  funext j
  rw [pcWeight, pcWeight, ← Finset.mul_sum, mul_div_mul_left _ _ ha]

variable {F : Type*} [NormedAddCommGroup F] [NormedSpace ℝ F]

/-- R² of regressing `y` on the covariates: `P` is the least-squares hat map (fitted values, linear in `y`),
`P₀` the fit of the intercept alone. -/
noncomputable def rsq (P P₀ : F →ₗ[ℝ] F) (y : F) : ℝ := 1 - ‖y - P y‖ ^ 2 / ‖y - P₀ y‖ ^ 2

theorem rsq_smul (P P₀ : F →ₗ[ℝ] F) (hc : c ≠ 0) (y : F) : rsq P P₀ (c • y) = rsq P P₀ y := by
  simp only [rsq, map_smul, ← smul_sub, norm_smul, mul_pow]
  rw [mul_div_mul_left _ _ (pow_ne_zero 2 (norm_ne_zero_iff.mpr hc))]

/-- The cell-cycle term of one batch: the variance-weighted R² of the PC scores regressed on S and G2M. -/
noncomputable def weightedR2 {m : ℕ} (P P₀ : F →ₗ[ℝ] F) (var : Fin m → ℝ) (score : Fin m → F) : ℝ :=
  ∑ j, pcWeight var j * rsq P P₀ (score j)

/-- **Proof S (cell cycle).** Scaling the embedding by `c ≠ 0` scales the PC variances by `c²` and the PC scores
by `c`; the variance-weighted R² is unchanged. -/
theorem weightedR2_scale {m : ℕ} (P P₀ : F →ₗ[ℝ] F) (hc : c ≠ 0) (var : Fin m → ℝ) (score : Fin m → F) :
    weightedR2 P P₀ (fun l => (c * c) * var l) (fun j => c • score j) = weightedR2 P P₀ var score := by
  simp only [weightedR2, pcWeight_smul (mul_ne_zero hc hc), rsq_smul P P₀ hc]

end cellcycle

end MetricAxioms
