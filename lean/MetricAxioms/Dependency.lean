/-
Copyright (c) 2026 metricscape contributors. Released under the MIT license.

# Proofs L and B: metrics that do not read a column

* **L** — label clones for iLISI, kBET and cell cycle. These metrics do not read cell-type labels, so splitting a
  cell type into two labels leaves their inputs, and hence their scores, unchanged.
* **B** — batch clones and IIA for NMI, ARI and cLISI. These metrics do not read batch labels.
  - Batch clones: splitting a batch leaves their inputs unchanged.
  - IIA: the two simulated datasets share the batch-free data and the cell-type labels; both candidates are
    built from these alone, so every score, every gain of merging, and the violation are equal / zero.

Which metric reads which column is the table "What each metric reads" in `docs/metric_axioms_proofs.md`,
read from the scib-metrics 0.6.3 source; here it is the hypothesis `IgnoresCellType` / `IgnoresBatch`.
-/
import MetricAxioms.Basic

namespace MetricAxioms

variable {ι E L B X : Type*}

/-- A metric that does not read the cell-type column. -/
def IgnoresCellType (f : Dataset ι E L B X → ℝ) : Prop :=
  ∀ D : Dataset ι E L B X, ∀ c : ι → L, f (D.withCellType c) = f D

/-- A metric that does not read the batch column. -/
def IgnoresBatch (f : Dataset ι E L B X → ℝ) : Prop :=
  ∀ D : Dataset ι E L B X, ∀ b : ι → B, f (D.withBatch b) = f D

/-- Every metric that is a function of the embedding, the batches and the extra columns ignores cell types
(iLISI, kBET, cell cycle). -/
theorem ignoresCellType_of_factor (g : (ι → E) → (ι → B) → (ι → X) → ℝ) :
    IgnoresCellType (fun D : Dataset ι E L B X => g D.emb D.batch D.extra) :=
  fun _ _ => rfl

/-- Every metric that is a function of the embedding, the cell types and the extra columns ignores batches
(NMI, ARI, cLISI). -/
theorem ignoresBatch_of_factor (g : (ι → E) → (ι → L) → (ι → X) → ℝ) :
    IgnoresBatch (fun D : Dataset ι E L B X => g D.emb D.cellType D.extra) :=
  fun _ _ => rfl

/-- **Proof L.** Label clones: any relabelling of the cell types (in particular splitting one type into two
labels at random) leaves a metric that ignores cell types unchanged. -/
theorem labelClones_invariant {f : Dataset ι E L B X → ℝ} (hf : IgnoresCellType f)
    (D : Dataset ι E L B X) (c : ι → L) : f (D.withCellType c) = f D :=
  hf D c

/-- **Proof B, batch clones.** Any relabelling of the batches leaves a metric that ignores batches unchanged. -/
theorem batchClones_invariant {f : Dataset ι E L B X → ℝ} (hf : IgnoresBatch f)
    (D : Dataset ι E L B X) (b : ι → B) : f (D.withBatch b) = f D :=
  hf D b

/-- The two datasets of the IIA check. They share the batch-free data `xTrue` (the simulator draws biology, cell
cycle and noise from streams separate from the batch assignment) and the cell-type labels; only the batch
assignment differs: the last cell type is shared by all batches (`batchShared`) or present only in `batch_0`
(`batchSpecific`). -/
structure IIASetup (ι E L B X : Type*) where
  xTrue : ι → E
  cellType : ι → L
  extra : ι → X
  batchShared : ι → B
  batchSpecific : ι → B
  /-- `merged` moves one cell type onto another, using only `xTrue` and the labels. -/
  merge : (ι → E) → (ι → L) → (ι → E)

namespace IIASetup

variable (S : IIASetup ι E L B X)

/-- A candidate embedding scored on the dataset with batch column `b`. -/
def dataset (b : ι → B) (emb : ι → E) : Dataset ι E L B X := ⟨emb, S.cellType, b, S.extra⟩

/-- Gain of the wrong `merged` method over the oracle, on the dataset with batch column `b`. -/
def gain (f : Dataset ι E L B X → ℝ) (b : ι → B) : ℝ :=
  f (S.dataset b (S.merge S.xTrue S.cellType)) - f (S.dataset b S.xTrue)

/-- The IIA violation as `metricscape.eval.is_iia` computes it: merging must not gain more when the type is
batch-specific than when it is shared. -/
def violation (f : Dataset ι E L B X → ℝ) : ℝ :=
  max 0 (S.gain f S.batchSpecific - S.gain f S.batchShared)

/-- **Proof B, IIA.** For a metric that ignores batches the gains are equal and the violation is `0`. -/
theorem violation_eq_zero {f : Dataset ι E L B X → ℝ} (hf : IgnoresBatch f) : S.violation f = 0 := by
  have h : ∀ emb : ι → E, f (S.dataset S.batchSpecific emb) = f (S.dataset S.batchShared emb) := by
    intro emb
    have h1 := hf (S.dataset S.batchShared emb) S.batchSpecific
    exact h1
  simp [violation, gain, h]

end IIASetup

end MetricAxioms
