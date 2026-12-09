"""Subsample a raw single-cell Perturb-seq h5ad to N perturbations + all control cells.

Perturbations are drawn as `rng.permutation(eligible)[:N]` with a fixed seed, so a smaller N is a
subset of a larger N and results stay comparable when scaling up. Output is raw counts, CSR float32.
"""

import argparse
from pathlib import Path

import anndata as ad
import h5py
import numpy as np
import scipy.sparse as sp

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--input", required=True)
parser.add_argument("--output", required=True)
parser.add_argument("--n_perturbations", type=int, default=500)
parser.add_argument(
    "--min_cells",
    type=int,
    default=50,
    help="smaller perturbations give half-splits too noisy to be a useful replicate",
)
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--perturb_col", default="gene")
parser.add_argument("--control_label", default="non-targeting")
parser.add_argument("--block_rows", type=int, default=20_000)
args = parser.parse_args()

adata = ad.read_h5ad(args.input, backed="r")
genes = adata.obs[args.perturb_col].astype(str)
counts = genes.value_counts()
assert args.control_label in counts.index, f"no '{args.control_label}' cells"
eligible = np.sort(counts.index[(counts >= args.min_cells) & (counts.index != args.control_label)].to_numpy())
assert args.n_perturbations <= len(eligible), f"only {len(eligible)} eligible perturbations"
chosen = np.random.default_rng(args.seed).permutation(eligible)[: args.n_perturbations]
print(
    f"{len(eligible)} perturbations with >= {args.min_cells} cells; keeping {len(chosen)} "
    f"+ {counts[args.control_label]} control cells",
    flush=True,
)

keep = genes.isin(set(chosen) | {args.control_label}).to_numpy()
rows = np.flatnonzero(keep)

# Dense X: scan contiguous blocks (cells are not grouped by perturbation, so fancy indexing on
# the h5py dataset would be far slower than a sequential read).
with h5py.File(args.input, "r") as f:
    X = f["X"]
    if isinstance(X, h5py.Dataset):
        blocks = []
        for start in range(0, X.shape[0], args.block_rows):
            stop = min(start + args.block_rows, X.shape[0])
            m = keep[start:stop]
            if m.any():
                blocks.append(sp.csr_matrix(X[start:stop][m], dtype=np.float32))
            print(f"\r  read {stop}/{X.shape[0]} rows", end="", flush=True)
        print()
        counts_matrix = sp.vstack(blocks, format="csr")
    else:
        counts_matrix = None
if counts_matrix is None:  # sparse on disk: anndata's backed row slicing is efficient enough
    counts_matrix = sp.csr_matrix(adata[rows].to_memory().X, dtype=np.float32)

assert counts_matrix.shape[0] == len(rows)
assert np.all(counts_matrix.data == np.round(counts_matrix.data)), "X must be raw integer counts"

obs_cols = [c for c in [args.perturb_col, "gene_id", "gem_group", "UMI_count"] if c in adata.obs.columns]
obs = adata.obs.iloc[rows][obs_cols].copy()
obs[args.perturb_col] = obs[args.perturb_col].astype(str)
var = adata.var[["gene_name"]].copy()
out = ad.AnnData(
    X=counts_matrix,
    obs=obs,
    var=var,
    uns={
        "source": str(args.input),
        "seed": args.seed,
        "min_cells": args.min_cells,
        "perturbations": np.asarray(chosen, dtype=str),
    },
)
print(out, flush=True)
Path(args.output).parent.mkdir(parents=True, exist_ok=True)
out.write_h5ad(args.output)
print("Wrote", args.output)
