# Metric axioms: formal statements, proofs and counterexamples

This page states precisely what is proven about the integration metrics and what is refuted:

1. the objects (datasets, candidates, metrics);
2. the axioms, exactly as `metricscape.eval` checks them;
3. the metrics, exactly as the notebook computes them;
4. the theorems, in words, with the Lean 4 name of each and the hypotheses it needs;
5. the counterexamples, each with a short explanation.

The informal proofs are in [metric_axioms_proofs.md](metric_axioms_proofs.md) and the Lean code is in
[`lean/`](https://github.com/lueckenlab/metricscape/tree/main/lean).

## 1 Objects

**Dataset.** A dataset is $D = (I, x, \ell, b, z)$ with:

- a finite set of cells $I$, with $n = |I|$;
- an embedding $x : I \to E$, where $E$ is a real inner-product space (in practice $\mathbb{R}^d$);
- cell-type labels $\ell : I \to L$;
- batch labels $b : I \to B$;
- extra per-cell data $z : I \to Z$: the uncorrected expression and the S/G2M scores, used only by the cell-cycle score.

A candidate (an "integration method") is an embedding $x$ for the same cells. A metric is a function
$M(D) \in \mathbb{R}$, where $D$ contains the candidate embedding.

**Scores of a candidate set.** For candidates $C$, write $s_c = M(D_c)$, where $D_c$ is $D$ with embedding $x_c$.
A check compares the score vectors $s$ (before) and $s'$ (after) under a perturbation $T$.

- **Strong violation:** $V_{\text{strong}} = \max_{c \in C} |s'_c - s_c|$.
- **Weak violation:** the largest reversal of a clear ranking,
  $V_{\text{weak}} = \max \{\, s'_b - s'_a \;:\; s_a - s_b > \tau \,\} \cup \{0\}$.

A check passes when its violation is at most $\tau$; $\tau = 0.02$, and $\tau = 0.05$ for symmetry. The exact axiom
behind the strong version is $M \circ T = M$. Behind the weak version it is "$s_a > s_b \Rightarrow s'_a \ge s'_b$".
**Every theorem below proves the exact, strong form**, $M(T D) = M(D)$ for every dataset. That implies the weak
form and implies that the check passes for every simulation and every tolerance.

## 2 Axioms as checked

Each axiom is a perturbation $T$ and a version. "Candidates" means `standard_candidates` (oracle, partial,
unintegrated, half_biology, no_biology) unless stated otherwise.

| axiom            | perturbation $T$                                                                                                                                                                                                                                       | version and requirement                                                                                                               |
| ---------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------- |
| anonymity        | random $\pi \in S_n$: $(x, \ell, b, z) \mapsto (x \circ \pi, \ell \circ \pi, b \circ \pi, z \circ \pi)$                                                                                                                                                | strong                                                                                                                                |
| label clones     | one type $t$, its cells split at random into $t', t''$; $x, b, z$ unchanged                                                                                                                                                                            | strong                                                                                                                                |
| batch clones     | one batch split at random into two labels; $x, \ell, z$ unchanged                                                                                                                                                                                      | weak                                                                                                                                  |
| symmetry (batch) | simulate with batch effect 0, so the batch labels are random (imbalanced sizes)                                                                                                                                                                        | every candidate must reach the maximum 1: $\max(1 - \min_c s_c,\ \max_c s_c - \min_c s_c) \le 0.05$                                   |
| symmetry (bio)   | permute $\ell$ and the S/G2M scores across cells by a random $\pi$; $x$ unchanged                                                                                                                                                                      | all candidates tie: $\max_c s_c - \min_c s_c \le 0.05$                                                                                |
| homogeneity      | $I' = \{1,\dots,m\} \times I$, $m = 2$; every copy $(k, i)$ carries $x_i, \ell_i, b_i, z_i$                                                                                                                                                            | weak                                                                                                                                  |
| IIA              | two datasets with the same batch-free data $x^\ast$: the last type is shared by all batches ($D_0$) or only in `batch_0` ($D_1$). Candidates: oracle $= x^\ast$, and merged $=$ $x^\ast$ with the last type translated onto the centroid of the first. | $g_j = s_{\text{merged}}(D_j) - s_{\text{oracle}}(D_j)$; $V = \max(0, g_1 - g_0) \le \tau$                                            |
| consistency      | two lineages $I = I_1 \sqcup I_2$; two extra candidates integrate one lineage well and the other poorly                                                                                                                                                | if $s_a(D\vert_{I_k}) - s_b(D\vert_{I_k}) > \tau$ for both $k$, then $s_b(D) - s_a(D) \le \tau$                                       |
| monotonicity     | a family $x_q$, $q \in \{0, .25, .5, .75, 1\}$, removing more batch effect (batch metrics) or keeping more biology (bio metrics), at imbalance 0 and 0.5                                                                                               | $s(x_q)$ non-decreasing in $q$, up to $\tau$                                                                                          |
| Pareto           | candidates plus controls (no_integration, shuffle_integration, shuffle_integration_by_cell_type)                                                                                                                                                       | $\max_{c \ne \text{oracle}} s_c - s_{\text{oracle}} \le \tau$                                                                         |
| global structure | drift_islands: $x_i \mapsto x_i + u_{\ell_i}$, a random translation per cell type (clusters and their mixing kept)                                                                                                                                     | bio: $s_{\text{oracle}} - s_{\text{drift}} > \tau$ (must notice). Batch: $\lvert s_{\text{oracle}} - s_{\text{drift}}\rvert \le \tau$ |
| isometry         | $x \mapsto Qx + t$, $Q$ a random orthogonal matrix, $\lVert t \rVert = 20$                                                                                                                                                                             | strong                                                                                                                                |
| scale            | $x \mapsto c\,x$, $c = 10$                                                                                                                                                                                                                             | strong                                                                                                                                |
| dimension        | $x \mapsto (x, \varepsilon) \in \mathbb{R}^{d+m}$, $\varepsilon \sim \mathcal{N}(0, \sigma^2 I_m)$, $m \in \{40, 190\}$, on `diverse_candidates`                                                                                                       | weak, worst $m$                                                                                                                       |
| density          | the largest type is spread by a factor 2 about its centre; the dataset and candidates are rebuilt                                                                                                                                                      | weak                                                                                                                                  |
| hyperparameters  | the metric's own setting $p$ varied (e.g. $k$); `diverse_candidates`                                                                                                                                                                                   | weak, between every pair of settings                                                                                                  |

## 3 Metrics as computed

Notation:

- $d_{ij} = \lVert x_i - x_j \rVert$.
- $N_k(i)$ is the list of $i$'s $k$ nearest neighbours (exact kNN; $i$ is its own first neighbour).
- $\pi_\beta$ is the share of cells in batch $\beta$.

**kBET** ($k = 50$, $\alpha = 0.05$). For cell $i$, let $n_{i\beta} = |\{j \in N_k(i) : b_j = \beta\}|$. Then

$$\chi^2_i = \sum_\beta \frac{(n_{i\beta} - k\pi_\beta)^2}{k\pi_\beta},\qquad p_i = 1 - F_{\chi^2_{|B|-1}}(\chi^2_i),\qquad \text{kBET} = \frac1n \sum_i \mathbf 1[p_i \ge \alpha].$$

**LISI** ($k = 90$, perplexity $P = \lfloor k/3 \rfloor$). For cell $i$ and $j \in N_k(i) \setminus \{i\}$:

- Gaussian weights $p_{ij}(\beta) = e^{-\beta d_{ij}} / \sum_l e^{-\beta d_{il}}$.
- $\beta_i$ solves $H(p_i(\beta_i)) = \log P$, where $H$ is the entropy.
- Simpson index $\lambda_i = \sum_y \big(\sum_{j : y_j = y} p_{ij}\big)^2$, where $y$ is the batch label for iLISI and the cell-type label for cLISI.
- $\text{LISI}_i = 1/\lambda_i$.

The scores are $\text{iLISI} = (\operatorname{median}_i \text{LISI}^b_i - 1)/(|B| - 1)$ and
$\text{cLISI} = (|L| - \operatorname{median}_i \text{LISI}^\ell_i)/(|L| - 1)$.

**NMI, ARI** (15-NN). UMAP memberships:

- $w_{ij} = \exp(-\max(0, d_{ij} - \rho_i)/\sigma_i)$;
- $\rho_i$ is the smallest positive neighbour distance;
- $\sigma_i$ solves $\sum_j w_{ij} = \log_2 k$, with a lower bound of $10^{-3}$ times the mean distance;
- the graph is symmetrised as $W + W^\top - W \circ W^\top$.

Leiden (igraph, seed 42) at resolutions $r \in \{0.2, 0.4, \dots, 2.0\}$ gives partitions $P_r$. With
$r^\ast = \arg\max_r \text{NMI}(P_r, \ell)$, report $\text{NMI}(P_{r^\ast}, \ell)$ and $\text{ARI}(P_{r^\ast}, \ell)$.

**BRAS** (cosine). Cosine distance $\delta(x, y) = 1 - \langle x, y \rangle/(\lVert x \rVert \lVert y \rVert)$.
Within each cell type $t$ present in at least 2 batches, for cell $i$:

- $a_i$ = mean $\delta$ to the type-$t$ cells of its own batch;
- $\bar b_i$ = mean $\delta$ to all type-$t$ cells of the other batches ("mean_other");
- $s_i = (\bar b_i - a_i)/\max(a_i, \bar b_i)$.

Then $\text{BRAS} = \operatorname{mean}_t \operatorname{mean}_{i : \ell_i = t} (1 - |s_i|)$.

**sBEE** ($k = 90$, sensitivity $\kappa = 0.15$). For cell $i$ of type $t$ in batch $\beta$, it combines two parts:

- $J_i = 1 - \text{JSD}(q_i, \bar q_t)$. Here $q_i$ is the batch distribution of the same-type cells in $N_k(i)$, and $\bar q_t$ is the global batch distribution of type $t$.
- $R_i = \exp(-|1 - \min(r_i, 1)|/\kappa)$. Here $r_i$ is the median Euclidean distance to the same-type cells of $i$'s own batch, divided by the median distance to the same-type cells of other batches.

The per-cell score is $h_i = 2 J_i R_i/(J_i + R_i)$, and
$\text{sBEE} = \operatorname{mean}_t \operatorname{mean}_\beta \operatorname{mean}_{i \in (t, \beta)} h_i$.

**Cell cycle.** For each batch $\beta$ and a data matrix $Y$ (the uncorrected data for "before", the embedding for
"after"):

- PCA with $n_c = \min(50, \min(n_\beta, d) - 1)$ components gives variances $\lambda_j$ and scores $u_j$.
- $R^2_j$ is the $R^2$ of regressing $u_j$ on (S, G2M) with an intercept.
- $V(Y) = \sum_j R^2_j \lambda_j / \sum_j \lambda_j$.
- $\text{score}_\beta = \max(0, 1 - |V_{\text{after}} - V_{\text{before}}|/V_{\text{before}})$.

The cell-cycle score is the mean of $\text{score}_\beta$ over the batches.

## 4 What is proven

### 4.1 Two layers

Each result has two layers, and only the second is machine-checked.

- **Modelling (read from the source, not proven).** Each Python implementation is a function of the form the
  theorem talks about. For example: "iLISI does not read $\ell$", "kBET reads $x$ only through the kNN
  indices", "NMI/ARI are a function of the distance matrix and $\ell$". These claims come from reading
  scib-metrics 0.6.3 (the table _What each metric reads_ in the proofs page). They are not verified against the
  Python code.
- **Mathematics (proven in Lean 4 + Mathlib, no `sorry`).** Given that form, the score is invariant. The only
  axioms used are Lean's standard ones: `propext`, `Classical.choice`, `Quot.sound`.

The assumptions enter as follows:

- A1 (exact arithmetic) is implicit, because Lean works in $\mathbb{R}$.
- A3 (exact calibration) is an explicit hypothesis `huniq`: the calibration equation has a unique root.
- A5 is the explicit hypothesis $d \le n_\beta$.
- A2 (unique kNN lists, distinct covariance eigenvalues) and A4 (Leiden is a deterministic function of the
  weighted graph and node order) are used in the modelling step. They justify treating "the kNN list", "the
  PCs" and "the Leiden partition" as functions of the distances or of the Gram matrix.

### 4.2 The theorems

Throughout, $D$ is an arbitrary dataset, of any size and any embedding.

**Theorem L (label clones), for iLISI, kBET and cell cycle.**
Suppose $M$ does not depend on $\ell$, i.e. $M(D[\ell := \ell']) = M(D)$ for all $\ell'$. Then
$M(T_{\text{label clones}} D) = M(D)$.
_Proof._ Splitting a type only replaces $\ell$. ∎
Lean: `labelClones_invariant`, `ignoresCellType_of_factor`.

**Theorem B (batch clones and IIA), for NMI, ARI and cLISI.**
Suppose $M$ does not depend on $b$. Then:

- (i) $M(T_{\text{batch clones}} D) = M(D)$.
- (ii) In the IIA set-up, if both datasets share $x^\ast$, $\ell$ and $z$, and "merged" is a function of $(x^\ast, \ell)$ alone, then $g_0 = g_1$ and the IIA violation is $0$.

_Proof._ Both datasets of (ii) differ only in $b$, so each candidate gets the same score in both. ∎
Lean: `batchClones_invariant`, `IIASetup.violation_eq_zero`.
_Modelling:_ the simulator draws $x^\ast$ from random streams separate from the batch assignment.

**Theorem P (anonymity), for cLISI, iLISI, kBET, BRAS, sBEE and cell cycle.**
Let $\pi$ be any permutation of $I$. Two forms are covered.

- (a) **Local scores.** $M(D) = \text{agg}\big(\{\!\{ \Phi(\text{lab}_i, \text{view}_i, \text{counts}) : i \in I \}\!\}\big)$, where:
    - $\text{lab}_i = (\ell_i, b_i, z_i)$;
    - $\text{view}_i = \{\!\{ (\delta(x_i, x_j), \text{lab}_j) : j \ne i \}\!\}$ is the multiset of distances to and labels of the other cells;
    - counts is the multiset of all labels;
    - $\Phi$, agg and $\delta$ are arbitrary.

    Then $M(\pi D) = M(D)$. This form covers LISI, kBET, BRAS and sBEE: each cell's value depends on its own labels and on what it "sees", and the score aggregates the multiset of these values. Lean: `localScore_permute`.
- (b) **Row multisets.** $M(D) = G(\{\!\{ (x_i, \text{lab}_i) : i \in I \}\!\})$ for any $G$. Then $M(\pi D) = M(D)$. This covers cell cycle: PCA and least squares per batch depend only on the multiset of rows. Lean: `rowScore_permute`.

_Proof._ The multisets are equal, because $\pi$ only reorders them. ∎
_Not covered:_ NMI and ARI. Leiden depends on node order, so their score is not a function of these multisets.

**Theorem I (isometry), for NMI, ARI, cLISI, iLISI, kBET, sBEE and cell cycle.**
Let $f(x) = Qx + t$ be an affine isometry of $E$.

- (a) The Euclidean distance matrix is unchanged: $d(f x_i, f x_j) = d(x_i, x_j)$. Hence every $M$ of the form $F(\text{distance matrix}, \text{labels})$ is unchanged. This covers kNN lists, UMAP graphs, Leiden (A4), LISI, kBET, and the sBEE distance medians. Lean: `distMatrix_isometry`, `distScore_isometry`, `localScore_isometry`.
- (b) Within any subset $S$ of cells (a batch), the centred rows satisfy $f(x_i) - \overline{f(x)}_S = Q\,(x_i - \bar x_S)$. Hence the centred Gram matrix $G_{ij} = \langle x_i - \bar x_S, x_j - \bar x_S \rangle$ is unchanged. Every $M$ that reads the embedding only through the per-batch centred Gram matrices is unchanged. Lean: `centeredOn_isometry`, `gramOn_isometry`, `gramScore_isometry`.

_Modelling for cell cycle:_ PCA scores and variances are functions of the centred Gram matrix: up to sign, $u_j$ is the $j$-th eigenvector of $G$ times $\sqrt{\text{eigenvalue}}$, and A2 makes it unique. $R^2$ does not see the sign. ∎
_Not covered:_ BRAS. Cosine distance is not a function of Euclidean distances: a translation changes the angles at the origin.

**Theorem S (scale), for all eight metrics.** Let $c > 0$ and $x \mapsto c x$.

- **Distances:** $d \mapsto c\,d$ (`distMatrix_scale`). The neighbour rank of $j$ for $i$, $|\{l : d_{il} < d_{ij}\}|$, is unchanged, so every kNN set is unchanged (`rank_scale`, `knn_scale`). This settles kBET and the JSD part of sBEE.
- **UMAP:**
    - If $\rho$ is the smallest positive distance, then $c\rho$ is the smallest positive scaled distance (`isRho_scale`).
    - $w(c\rho, c\sigma, c d) = w(\rho, \sigma, d)$ (`umapW_scale`).
    - Hence if $\sigma$ solves the calibration for $d$ and the calibration for $c\,d$ has the unique root $\sigma'$ (A3), then $\sigma' = c\sigma$ (`sigma_scale`).
    - The lower bound scales too (`sigmaFloor_scale`).
    - Every membership is unchanged (`umap_memberships_scale`), so is the graph, and by A4 so are the Leiden partitions, NMI and ARI.
- **LISI:**
    - $p_j(\beta/c;\, c\,d) = p_j(\beta;\, d)$ (`lisiP_scale`), and the same holds for the entropy (`lisiEntropy_scale`).
    - Under A3 the recalibrated precision is $\beta' = \beta/c$ (`beta_scale`).
    - The Simpson index is unchanged (`simpson_scale`), hence so is every LISI.
- **BRAS:** $\delta(cx, cy) = \delta(x, y)$ (`cosDist_smul`), so every cosine local score is unchanged (`localScore_cos_scale`).
- **sBEE:** $\operatorname{median}(c\,s) = c \operatorname{median}(s)$, with the NumPy convention for even sizes (`median_scale`). Hence the ratio of two medians is unchanged (`medianRatio_scale`).
- **Cell cycle:**
    - The scatter matrix scales by $c^2$ (`scatter_smul`), with the same eigenvectors (`eigen_smul`).
    - The PC scores scale by $c$ (`pcScore_smul`).
    - The weights $\lambda_j/\sum \lambda$ are unchanged by a common factor (`pcWeight_smul`).
    - $R^2(c\,y) = R^2(y)$ for any linear least-squares hat map (`rsq_smul`).
    - Hence $V$ is unchanged (`weightedR2_scale`). "Before" uses the unscaled data and is unchanged anyway. ∎

**Theorem H (homogeneity), for cell cycle.** Copy every cell $m \ge 1$ times. In each batch with $n_\beta \ge d$
cells (A5):

- the mean is unchanged (`mean_dup`);
- the scatter matrix becomes $m$ times the old one (`scatter_dup`), with the same eigenvectors (`eigen_dup`) and the same weights (`pcWeight_dup`);
- the least-squares objective is multiplied by $m$, so it has the same minimisers (`isMinOn_dup`);
- both sums of squares are multiplied by $m$, so $R^2$ is unchanged (`rsq_dup`);
- $n_c = \min(50, \min(m n_\beta, d) - 1)$ is unchanged (`ncomp_dup`).

So every per-batch score and their mean are unchanged. ∎

### 4.3 What these theorems do not say

- **Floating point.** They are statements about the exact real-number computation. In the code, the bisections
  stop at a tolerance of $10^{-5}$, so scale invariance of NMI, ARI and LISI holds only up to that tolerance.
- **The Python code.** They do not prove that the Python code computes these functions. That link is the
  modelling layer: read from the source, not verified.
- **Other cells of the table.** Nothing is proven for any cell not listed above. An open cell (?) only means
  that no counterexample was found in 40 random simulations.

## 5 Results table

✓X = proven (theorem X). ✗ = refuted by a counterexample. ? = open.

| axiom            | NMI | ARI | cLISI | cell cycle | iLISI | kBET | BRAS | sBEE |
| ---------------- | --- | --- | ----- | ---------- | ----- | ---- | ---- | ---- |
| anonymity        | ✗   | ✗   | ✓P    | ✓P         | ✓P    | ✓P   | ✓P   | ✓P   |
| label clones     | ✗   | ✗   | ✗     | ✓L         | ✓L    | ✓L   | ✗    | ✗    |
| batch clones     | ✓B  | ✓B  | ✓B    | ?          | ?     | ?    | ?    | ?    |
| symmetry         | ?   | ?   | ✗     | ✗          | ✗     | ✗    | ✗    | ✗    |
| homogeneity      | ✗   | ✗   | ?     | ✓H         | ?     | ?    | ?    | ?    |
| IIA              | ✓B  | ✓B  | ✓B    | ✗          | ?     | ✗    | ✗    | ✗    |
| consistency      | ✗   | ✗   | ?     | ✗          | ✗     | ?    | ?    | ?    |
| monotonicity     | ?   | ?   | ?     | ?          | ?     | ?    | ?    | ?    |
| Pareto           | ?   | ?   | ?     | ?          | ✗     | ✗    | ✗    | ✗    |
| global structure | ✗   | ✗   | ✗     | ?          | ?     | ✗    | ?    | ?    |
| isometry         | ✓I  | ✓I  | ✓I    | ✓I         | ✓I    | ✓I   | ✗    | ✓I   |
| scale            | ✓S  | ✓S  | ✓S    | ✓S         | ✓S    | ✓S   | ✓S   | ✓S   |
| dimension        | ✗   | ✗   | ✗     | ✗          | ✗     | ✗    | ?    | ✗    |
| density          | ✗   | ✗   | ?     | ?          | ?     | ?    | ?    | ?    |
| hyperparameters  | ✗   | ✗   | ?     | ✗          | ✗     | ✗    | ✗    | ✗    |

## 6 Counterexamples and why they happen

Each entry gives the worst case over 40 simulations, the number of failing simulations, and the mechanism.

### Anonymity

- **NMI, ARI** (up to 0.07 / 0.12; 3 / 4 of 40). Reordering the cells reorders the graph's nodes. Leiden visits
  nodes in that order, so even with the fixed seed it can return a different partition. The resolution is chosen
  by best NMI, so a small change of partition can switch the chosen resolution, which makes ARI jump more.

### Label clones

- **NMI, ARI** (oracle 1.00 → 0.93; 40/40). The two halves of a randomly split type are mixed in the embedding.
  No clustering can separate them, so the agreement with the finer labels drops, even for a perfect
  embedding.
- **cLISI** (up to 0.10; 40/40). The two clone labels are perfectly mixed, so each cell's neighbourhood holds two
  labels where there was one. The local Simpson index falls, and the scaling by $|L|$ changes as well.
- **BRAS, sBEE** (≈0.03–0.04; 2 / 7 of 40). Both average per cell type first. Splitting a type gives its cells two
  votes instead of one and shrinks each group, which shifts the mean.

### Symmetry

- **iLISI** (oracle 0.12 instead of 1; 40/40). With imbalanced random batches, a cell's neighbourhood reflects the
  global proportions. The effective number of batches is then below $|B|$, so the scaled iLISI is far below 1 even
  for perfect mixing.
- **kBET** (0.93 instead of 1; 10/40). A χ² test at level $\alpha$ rejects about a share $\alpha$ of perfectly
  mixed neighbourhoods by chance, and kNN neighbourhoods are not independent multinomial samples.
- **BRAS** (0.91 instead of 1; 25/40). Even with random batches, a cell is slightly closer to its own batch's
  cells by sampling noise. Averaging $|s_i|$ turns that noise into a systematic penalty.
- **sBEE** (0.84 instead of 1; 40/40). The same sampling noise, in its JSD and ratio parts. Small batches make the
  local batch proportions noisy, which the JSD counts as divergence.
- **cell cycle** (1.00 vs 0.00; 40/40). With shuffled S/G2M scores, $V_{\text{before}} \approx 0$. The score divides by
  $V_{\text{before}}$, so it is unstable: it is 1 or 0 depending on tiny differences.
- **cLISI** (0.34 vs 0.28; 1/40). With shuffled labels, embeddings that keep any local structure still give
  slightly different label neighbourhoods by chance.

### Homogeneity

- **NMI, ARI** (up to 0.13 / 0.46). Each copy sits at distance 0 from its original. That changes the kNN lists
  (half of each list is copies), $\rho_i$ and the UMAP graph, so Leiden sees a different, denser graph and other
  resolutions win.

### IIA

- **kBET** (0.85 → 0.96; 38/40). A batch-specific type can never be mixed, so its cells fail the test even in the
  oracle. Merging that type into a shared one surrounds its cells with other batches and the test passes. The
  wrong method gains only when the type is batch-specific.
- **cell cycle** (32/40, up to 0.09). Merging changes the per-batch PCA of `batch_0` differently when the moved
  type lives only there.
- **BRAS, sBEE** (≈0.02; 1/40 each). Borderline cases. BRAS skips types present in only one batch, which
  changes which types are averaged.

### Consistency (Simpson-type reversals)

- **NMI, ARI** (up to 0.18 / 0.05; 17 / 5 of 40). Clustering is global: on the full dataset, Leiden can merge across
  lineages or pick another resolution. So a method better on each lineage alone can lose on the union.
- **cell cycle, iLISI** (≈0.02–0.03; 1/40). Borderline. The per-batch or median aggregation weights the
  lineages differently from the subsets.

### Pareto

- **iLISI** (shuffle_integration_by_cell_type 0.49 > oracle 0.39; 19/40). Shuffling cells within a type mixes
  batches beyond the true mixing, including the batch-specific parts, so it scores higher than the oracle.
- **kBET** (0.99 > 0.96; 8/40). The same mechanism.
- **BRAS** (5/40) and **sBEE** (1/40), up to 0.05. These scores reward overlap of batches, not correctness, so
  no_biology or the shuffle controls can beat the oracle.

### Global structure

- **NMI, ARI** (0.78 → 1.00 and 0.75 → 1.00; 40/40). Moving clusters apart at random makes them better separated.
  Leiden then recovers the labels perfectly, so a biologically wrong layout scores higher.
- **cLISI** (0.94 → 1.00; 40/40). The same: it only checks local label purity.
- **kBET** (0.96 → 0.98; 2/40). Batch metrics should not move at all. Separating clusters changes a few
  neighbourhoods at cluster borders.

### Isometry

- **BRAS** (0.36 → 0.31; 13/40). Cosine distance measures angles at the origin. A shift by $t$ moves the origin
  relative to the data, so all angles and all silhouettes change.

### Dimension

All except BRAS (? only). The noise dimensions add the same variance to every distance:
$d^2_{ij} \mapsto d^2_{ij} + 2m\sigma^2 + O(\sqrt m)$. Real structure then has a smaller effect on the kNN lists.

- Batch metrics: neighbourhoods become more random, so methods that leave batch effects look mixed. For example,
  kBET smallest_batch_left 0.59 → 0.74 overtakes integration_0.8 0.42 → 0.91.
- Bio metrics: cell types blur and the ranking changes. For example, NMI biology_0.6 0.90 → 0.67 falls below
  smallest_batch_left 0.87 → 0.99.
- Cell cycle (39/40): the noise dominates the top PCs, so their $R^2$ falls. Its PC count
  ($\min(50, \cdot)$) also changes with $d$.

### Density

- **NMI, ARI** (up to 0.13 / 0.19). A more diffuse type fragments at the chosen resolution, or merges with a
  neighbour, so the label agreement of the candidates changes unequally and the ranking flips.

### Hyperparameters

- **kNN size $k$** (NMI, ARI, iLISI, kBET, sBEE). Small $k$ judges very local mixing and large $k$ global mixing.
  Methods that fail locally (smallest_batch_left) or globally (integration_0.6) swap places. Worst case: kBET
  0.79 vs 0.06 at $k = 10$, reversed at $k = 200$.
- **cell cycle, n_comps** (up to 0.89). With 2 PCs only the dominant axes count, with 9 also the weaker ones. Which
  candidate keeps the cell-cycle variance depends on that.
- **BRAS, cosine vs Euclidean** (2/40). Different geometries.
- **sBEE, sensitivity** (1/40). Changes how strongly the ratio penalty acts.
