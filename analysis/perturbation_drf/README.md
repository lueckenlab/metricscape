# Perturbation metrics: DRF of Pearson Δ on Replogle Perturb-seq

How much of a metric's range separates a useless prediction from a realistic best one? Per perturbation we
compute the dynamic range fraction (Miller et al. 2026), `DRF = (m(pos) − m(neg)) / (m(perfect) − m(neg))`, with:

- truth: Δ of a random half A of the perturbation's cells
- pos: Δ of the other half B (technical replicate)
- neg: leave-one-out mean Δ over all other perturbations in the dataset
- Δ: mean log1p(normalize_total 1e4) minus the pooled non-targeting control mean; the target gene is dropped
- metric: Pearson Δ (so m(perfect) = 1), averaged over 5 half-splits

`drf_techrep.ipynb` is the write-up: setup, results on Replogle 2022 RPE1 (essential genes) and K562 (genome-wide),
and a discussion of why perturbation data makes metrics tricky. Currently one metric on two datasets; built to add both.

```
subsample_dataset.py   raw single-cell h5ad -> N perturbations + all controls (nested: same seed, smaller N ⊂ larger N)
drf_techrep.py         -> results/<dataset>_n<N>/{per_perturbation,per_draw}.parquet
drf_techrep.ipynb      observed range, DRF / r_pos / r_neg vs covariates, discussion
environment.yml        conda env for the scripts and the notebook
```

## Run

Raw single-cell files (`rpe1_raw_singlecell_01.h5ad`, 8 GB; `K562_gwps_raw_singlecell_01.h5ad`, 62 GB) are on
figshare: https://plus.figshare.com/articles/dataset/20029387. `data/` and `results/` here are gitignored.

```bash
conda env create -f environment.yml && conda activate metricscape-perturbation
cd analysis/perturbation_drf
R=/path/to/replogle/raw
N=500
for spec in rpe1:rpe1_raw_singlecell_01.h5ad k562_gw:K562_gwps_raw_singlecell_01.h5ad; do
  ds=${spec%%:*}; f=${spec#*:}
  python subsample_dataset.py --input $R/$f --output data/${ds}_n${N}_seed0.h5ad --n_perturbations $N
  python drf_techrep.py --input data/${ds}_n${N}_seed0.h5ad --output_dir results/${ds}_n${N} --dataset_id $ds
done
```

The K562 subsample is a sequential scan of the 62 GB dense file (a few minutes; about 15 GB RAM at N = 2000).
Only perturbations with ≥ 50 cells are eligible (`--min_cells`): 1,611 of 2,393 in RPE1, 9,326 of 9,866 in
K562, so RPE1 caps at N = 1611. Set `N` in the notebook's first cell to match.

## Covariates in per_perturbation.parquet

- `n_cells`
- `effect_size` = ‖Δ‖₂ over all cells; has a sampling-noise floor ∝ 1/n_cells
- `effect_size_unbiased` = signed √(mean over splits of Δ_A·Δ_B); Δ_A·Δ_B is unbiased for the true ‖Δ‖₂², independent of n_cells
- `n_degs` = Welch t-test on log1p vs controls, BH q < 0.05 (a rough covariate on the same cells as the truth, not a calibrated DE call)
- `target_baseline_expr` = control mean of the target (log1p); `target_ctrl_frac_expr`
- `knockdown` = normalized target expression in the perturbation over controls (NaN if the target is not a readout gene)

## Adding datasets and metrics

- Dataset: any raw-count h5ad with a perturbation column and a control label (`--perturb_col`, `--control_label`);
  add it to `DATASETS` / `COLORS` in the notebook.
- Metric: `drf_techrep.py` builds truth, positive and negative per split; a new metric is another
  `m(pos, truth)`, `m(neg, truth)` pair with its own perfect score.
