/-
Copyright (c) 2026 metricscape contributors. Released under the MIT license.

# Proof H: homogeneity for cell cycle

The homogeneity check copies every cell `m` times, with all its labels and scores. The copies of a batch with
cells `ι` are indexed by `Fin m × ι`; copy `(k, i)` is cell `i`.

* `sum_dup`: every sum over cells is multiplied by `m`. Hence
  - `mean_dup`: the mean is unchanged;
  - the scatter matrix is multiplied by `m` (`sum_dup` with matrix values), so by `eigen_smul` the principal
    directions are unchanged, the variances are multiplied by `m` and their weights are unchanged
    (`pcWeight_smul`); the PC scores of a copy are those of its original.
* `isMinOn_dup`: the least-squares objective is multiplied by `m`, so the regression coefficients (its
  minimisers) are unchanged.
* `rsq_dup`: residual and total sums of squares are both multiplied by `m`, so R² is unchanged.
* `ncomp_dup`: the number of components `min(50, min(n_b, d) − 1)` is unchanged when `n_b ≥ d` (A5).

This holds for the uncorrected data ("before") and for the embedding ("after"), so every per-batch score and
their mean are unchanged; the weak version of the check (the ranking stays) follows.
-/
import MetricAxioms.Scale

set_option linter.unusedSectionVars false

namespace MetricAxioms

open Finset

variable {ι : Type*} [Fintype ι] {m : ℕ}

/-- `m` copies of every cell: copy `(k, i)` carries the values of cell `i`. -/
def dup (m : ℕ) {V : Type*} (x : ι → V) : Fin m × ι → V := fun p => x p.2

/-- Every sum over the copies is `m` times the sum over the cells. -/
theorem sum_dup {M : Type*} [AddCommMonoid M] (m : ℕ) (f : ι → M) :
    ∑ p : Fin m × ι, dup m f p = m • ∑ i, f i := by
  simp [dup, Fintype.sum_prod_type]

/-- The mean of the copies is the mean of the cells. -/
theorem mean_dup {E : Type*} [AddCommGroup E] [Module ℝ E] (hm : 0 < m) (x : ι → E) :
    ((Fintype.card (Fin m × ι) : ℝ)⁻¹) • ∑ p, dup m x p = ((Fintype.card ι : ℝ)⁻¹) • ∑ i, x i := by
  rcases isEmpty_or_nonempty ι with hι | hι
  · simp
  have hm' : (m : ℝ) ≠ 0 := by exact_mod_cast hm.ne'
  rw [sum_dup, Fintype.card_prod, Fintype.card_fin, Nat.cast_mul, ← Nat.cast_smul_eq_nsmul ℝ, smul_smul,
    mul_inv_rev, mul_assoc, inv_mul_cancel₀ hm', mul_one]

/-- The scatter matrix of the copies is `m` times that of the cells (so `eigen_smul` with `a = m` applies). -/
theorem scatter_dup {n : Type*} [Fintype n] (m : ℕ) (x : ι → n → ℝ) :
    ∑ p : Fin m × ι, Matrix.vecMulVec (dup m x p) (dup m x p) =
      (m : ℝ) • ∑ i, Matrix.vecMulVec (x i) (x i) := by
  rw [Nat.cast_smul_eq_nsmul ℝ, ← sum_dup m fun i => Matrix.vecMulVec (x i) (x i)]
  rfl

/-- The least-squares objective `∑ᵢ (yᵢ − ŷᵢ(β))²` over the copies is `m` times that over the cells, so it has
the same minimisers: the regression coefficients are unchanged. -/
theorem isMinOn_dup {β : Type*} (hm : 0 < m) (r : β → ι → ℝ) (b : β) :
    IsMinOn (fun b => ∑ p : Fin m × ι, dup m (r b) p ^ 2) Set.univ b ↔
      IsMinOn (fun b => ∑ i, r b i ^ 2) Set.univ b := by
  have h : ∀ b, ∑ p : Fin m × ι, dup m (r b) p ^ 2 = (m : ℝ) * ∑ i, r b i ^ 2 := fun b => by
    rw [← nsmul_eq_mul, ← sum_dup m fun i => r b i ^ 2]
    rfl
  have hm' : (0 : ℝ) < m := by exact_mod_cast hm
  simp only [isMinOn_iff, Set.mem_univ, true_imp_iff, h]
  exact forall_congr' fun b' => mul_le_mul_iff_of_pos_left hm'

/-- R² from residuals `res` and deviations from the mean `tot`. -/
noncomputable def rsqSums {κ : Type*} [Fintype κ] (res tot : κ → ℝ) : ℝ :=
  1 - (∑ i, res i ^ 2) / ∑ i, tot i ^ 2

/-- **Proof H (regression).** With unchanged coefficients and mean, the residuals and deviations of a copy are
those of its original; both sums of squares are multiplied by `m`, so R² is unchanged. -/
theorem rsq_dup (hm : 0 < m) (res tot : ι → ℝ) :
    rsqSums (dup m res) (dup m tot) = rsqSums res tot := by
  have h : ∀ f : ι → ℝ, ∑ p : Fin m × ι, dup m f p ^ 2 = (m : ℝ) * ∑ i, f i ^ 2 := fun f => by
    rw [← nsmul_eq_mul, ← sum_dup m fun i => f i ^ 2]
    rfl
  have hm' : (m : ℝ) ≠ 0 := by exact_mod_cast hm.ne'
  simp only [rsqSums, h, mul_div_mul_left _ _ hm']

/-- **Proof H (PCA weights).** The PC variances are multiplied by `m`; their weights are unchanged. -/
theorem pcWeight_dup {k : ℕ} (hm : 0 < m) (var : Fin k → ℝ) :
    pcWeight (fun l => (m : ℝ) * var l) = pcWeight var :=
  pcWeight_smul (by exact_mod_cast hm.ne') var

/-- **Proof H (principal directions).** Eigenvectors of the copies' scatter matrix are those of the cells'. -/
theorem eigen_dup {n : Type*} [Fintype n] (hm : 0 < m) (C : Matrix n n ℝ) (v : n → ℝ) (μ : ℝ) :
    ((m : ℝ) • C).mulVec v = ((m : ℝ) * μ) • v ↔ C.mulVec v = μ • v :=
  eigen_smul (by exact_mod_cast hm.ne') C v μ

/-- Number of principal components the score uses: `min(50, min(n_b, d) − 1)`. -/
def ncomp (n d : ℕ) : ℕ := min 50 (min n d - 1)

/-- **Proof H (number of components).** Unchanged by copying when the batch has at least `d` cells (A5). -/
theorem ncomp_dup {n d : ℕ} (hm : 0 < m) (hn : d ≤ n) : ncomp (m * n) d = ncomp n d := by
  have : d ≤ m * n := le_trans hn (Nat.le_mul_of_pos_left n hm)
  simp only [ncomp, Nat.min_eq_right hn, Nat.min_eq_right this]

end MetricAxioms
