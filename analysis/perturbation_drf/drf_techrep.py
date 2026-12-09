"""Per-perturbation dynamic range fraction (DRF) of Pearson delta, on single-cell Perturb-seq.

For each perturbation p, n_draws times, split its cells into random halves A and B:
  truth = delta_A = mean(A) - ctrl_mean     (log1p of library-size-normalised counts, target sum 1e4)
  pos   = delta_B = mean(B) - ctrl_mean     technical replicate (SCAPE's techrep_corr)
  neg   = mean delta over all *other* perturbations (leave-one-out dataset mean)
  DRF   = (r(pos, truth) - r(neg, truth)) / (1 - r(neg, truth))
ctrl_mean is the full pooled non-targeting mean, shared by both halves. The perturbation's own target
gene is dropped from every vector before correlating (its knockdown is trivially predictable).

Also writes per-perturbation covariates: n_cells, effect size, number of DEGs (Welch t-test vs
controls, BH q < 0.05), target baseline expression in controls, knockdown fraction.

effect_size = ||delta|| over all cells carries a sampling-noise floor of ~sum_g var_g / n_cells, so it
partly measures 1/n_cells. effect_size_unbiased uses the split-half dot product delta_A . delta_B: the
halves' noise is independent, so its expectation is ||true delta||^2 (plus the small shared-control
term sum_g var_g / n_ctrl). Averaged over draws; can be negative for null perturbations, so the
signed square root is reported.
"""

import argparse
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc
import scipy.sparse as sp
from scipy import stats

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--input", required=True, help="raw-count subset from subsample_dataset.py")
parser.add_argument("--output_dir", required=True)
parser.add_argument("--dataset_id", required=True)
parser.add_argument("--perturb_col", default="gene")
parser.add_argument("--control_label", default="non-targeting")
parser.add_argument("--n_draws", type=int, default=5)
parser.add_argument("--deg_q", type=float, default=0.05)
parser.add_argument("--seed", type=int, default=0)
args = parser.parse_args()

adata = ad.read_h5ad(args.input)
assert sp.issparse(adata.X)
sc.pp.normalize_total(adata, target_sum=1e4)
sc.pp.log1p(adata)
X = adata.X.tocsr()
genes = adata.obs[args.perturb_col].astype(str).to_numpy()
var_names = adata.var_names.to_numpy()
var_symbols = adata.var["gene_name"].astype(str).to_numpy()
n_genes = X.shape[1]

is_ctrl = genes == args.control_label
X_ctrl = X[is_ctrl]
n_ctrl = X_ctrl.shape[0]
ctrl_mean = np.asarray(X_ctrl.mean(axis=0)).ravel()
ctrl_var = (np.asarray(X_ctrl.multiply(X_ctrl).mean(axis=0)).ravel() - ctrl_mean**2) * n_ctrl / (n_ctrl - 1)
ctrl_norm = X_ctrl.copy()
ctrl_norm.data = np.expm1(ctrl_norm.data)
ctrl_norm_mean = np.asarray(ctrl_norm.mean(axis=0)).ravel()
ctrl_frac_expr = np.asarray((X_ctrl > 0).mean(axis=0)).ravel()

perts = np.sort(np.unique(genes[~is_ctrl]))
cells_of = {p: np.flatnonzero(genes == p) for p in perts}
print(f"{len(perts)} perturbations, {n_ctrl} control cells, {n_genes} genes", flush=True)


def target_column(p, idx):
    """Index of p's target gene among the readout genes, or None if it is not measured."""
    if "gene_id" in adata.obs.columns:
        ids = adata.obs["gene_id"].iloc[idx].astype(str).unique()
        assert len(ids) == 1, f"{p}: several target gene ids {ids}"
        hit = np.flatnonzero(var_names == ids[0])
        if len(hit):
            return int(hit[0])
    hit = np.flatnonzero(var_symbols == p)
    return int(hit[0]) if len(hit) == 1 else None


def pearson(a, b):
    """Pearson correlation of two vectors."""
    return float(np.corrcoef(a, b)[0, 1])


# pass 1: full-cell deltas (for the leave-one-out negative) and covariates
delta = np.empty((len(perts), n_genes))
target_cols = []
rows = []
for i, p in enumerate(perts):
    idx = cells_of[p]
    Xp = X[idx].toarray()
    n = Xp.shape[0]
    m = Xp.mean(axis=0)
    v = Xp.var(axis=0, ddof=1)
    delta[i] = m - ctrl_mean
    t_col = target_column(p, idx)
    target_cols.append(t_col)
    keep = np.ones(n_genes, bool)
    if t_col is not None:
        keep[t_col] = False

    # Welch t-test vs controls on log1p; genes with zero variance in both groups get p = 1
    se2_p, se2_c = v / n, ctrl_var / n_ctrl
    se = np.sqrt(se2_p + se2_c)
    with np.errstate(divide="ignore", invalid="ignore"):
        t = delta[i] / se
        df = (se2_p + se2_c) ** 2 / (se2_p**2 / (n - 1) + se2_c**2 / (n_ctrl - 1))
    pval = np.where(se > 0, 2 * stats.t.sf(np.abs(t), df), 1.0)
    qval = stats.false_discovery_control(pval[keep])

    rows.append(
        {
            "perturbation": p,
            "n_cells": n,
            "target_in_readout": t_col is not None,
            "effect_size": float(np.linalg.norm(delta[i][keep])),
            "n_degs": int((qval < args.deg_q).sum()),
            "target_baseline_expr": ctrl_mean[t_col] if t_col is not None else np.nan,
            "target_ctrl_frac_expr": ctrl_frac_expr[t_col] if t_col is not None else np.nan,
            "knockdown": (
                np.expm1(Xp[:, t_col]).mean() / ctrl_norm_mean[t_col]
                if t_col is not None and ctrl_norm_mean[t_col] > 0
                else np.nan
            ),
        }
    )
cov = pd.DataFrame(rows)

# pass 2: half-splits
neg_all = (delta.sum(axis=0, keepdims=True) - delta) / (len(perts) - 1)
i_chk = len(perts) // 2
assert np.allclose(neg_all[i_chk], np.delete(delta, i_chk, axis=0).mean(axis=0))

rng = np.random.default_rng(args.seed)
draws = []
for i, p in enumerate(perts):
    idx = cells_of[p]
    Xp = X[idx].toarray()
    n = Xp.shape[0]
    t_col = target_cols[i]
    keep = np.ones(n_genes, bool)
    if t_col is not None:
        keep[t_col] = False
    neg = neg_all[i][keep]
    for d in range(args.n_draws):
        perm = rng.permutation(n)
        a, b = perm[: n // 2], perm[n // 2 :]
        truth = (Xp[a].mean(axis=0) - ctrl_mean)[keep]
        pos = (Xp[b].mean(axis=0) - ctrl_mean)[keep]
        r_pos, r_neg = pearson(pos, truth), pearson(neg, truth)
        draws.append(
            {
                "perturbation": p,
                "draw": d,
                "r_pos": r_pos,
                "r_neg": r_neg,
                "drf": (r_pos - r_neg) / (1 - r_neg),
                "dot_ab": float(truth @ pos),
            }
        )
draws = pd.DataFrame(draws)
draws.insert(0, "dataset", args.dataset_id)
assert draws[["r_pos", "r_neg", "drf"]].notna().all().all(), "NaN correlations"
assert draws[["r_pos", "r_neg"]].abs().le(1 + 1e-9).all().all()

agg = draws.groupby("perturbation").agg(
    r_pos=("r_pos", "mean"),
    r_neg=("r_neg", "mean"),
    drf=("drf", "mean"),
    drf_sd=("drf", "std"),
    effect_size_sq_unbiased=("dot_ab", "mean"),
)
agg["effect_size_unbiased"] = np.sign(agg["effect_size_sq_unbiased"]) * np.sqrt(agg["effect_size_sq_unbiased"].abs())
per_pert = cov.merge(agg, left_on="perturbation", right_index=True)
per_pert.insert(0, "dataset", args.dataset_id)

out = Path(args.output_dir)
out.mkdir(parents=True, exist_ok=True)
per_pert.to_parquet(out / "per_perturbation.parquet", index=False)
draws.to_parquet(out / "per_draw.parquet", index=False)

print(
    per_pert[["n_cells", "n_degs", "effect_size", "effect_size_unbiased", "r_pos", "r_neg", "drf"]].describe().round(3)
)
print(f"target measured for {per_pert['target_in_readout'].mean():.0%} of perturbations")
print("Wrote", out)
