# In2Se3 [100] U-Net baseline

Script `In2Se3_unet.py` (adapted from `STO_unet.py`; every change with its reason is in `CHANGES.md`).
Run on one A100 (job 58753905), 2026-12-15. Results below are the **held-out test set**, seeds 1 and 2.

## Data and split
- `datasets_In2Se3/N1000_clean10_low0_high90`: 1000 images, 256x256, 0.099172 A/px (from recipe.json), 103 columns per image.
  100 clean + 900 high-dose (N_e 98-981 e/px, no "low" group), thickness 10-50 nm (200 each). There is no separate evaluation set and no zip.
- Fixed-seed (0) random split stratified by thickness x group: **900 train+val / 100 test (9:1)**; the 900 are split again into 810 train / 90 val (val used only for early stopping/LR schedule).
  Test = 10 clean + 90 high images, 8954 columns per seed. Ids saved in `split.json` in each model folder. Test images are never used for training or early stopping.
- Levels: clean, N100 (<178 e/px), N316 (178-562), N1000 (>=562), plus thickness T10..T50.

## Settings (original defaults, no tuning)
mse loss, target width 0.4 A (4.03 px), AdamW lr 1e-3, wd 1e-4, batch 16, plateau LR schedule, early stopping patience 12 checks of 250 steps, max 30000 steps,
flip augmentation, bf16 training, flip-averaging at test, peak threshold 0.2, within-channel min distance 1.4 A, cross-channel NMS 1.0 A, match tolerance 0.5 A, edge margin 0.8 A.
7.76 M parameters, 3 output channels. Seed 1: 20250 steps, 14.9 min, best step 17250. Seed 2: 21000 steps, 15.5 min, best step 18000.

## Commands
```
export PYTHONPATH=/scratch/ypz5502/hackathon_1.20/pylibs   # scipy, matplotlib, tifffile
PY=/storage/work/ypz5502/dinov3_gbsf/env/bin/python
$PY In2Se3_unet.py --check
$PY In2Se3_unet.py --train --seed 1      # trains, then evaluates on the test split
$PY In2Se3_unet.py --train --seed 2
$PY In2Se3_unet.py --eval-all            # eval_summary.csv, eval_columns.csv, eval_distances.csv per model
$PY In2Se3_unet.py --summary             # In2Se3_runs/results/comparison.csv
$PY In2Se3_unet.py --plot --model N1000_clean10_low0_high90/seed1
$PY In2Se3_unet.py --predict-image big.tif --pixel-A 0.08 --model N1000_clean10_low0_high90/seed1 --out pred.csv
```
Whole pipeline as a Slurm job: `jobs/all.sh`. Outputs: `In2Se3_runs/models/<dataset>/seed*/` (model, config, split, eval CSVs, `figures/`), `In2Se3_runs/results/comparison.csv`.

## Results (absolute errors)
All errors are **absolute values**: each cell is `mean |error| / std of |error|` in pm, averaged over the runs named in the heading. Direction (sign) is not distinguished. Detection rate 1.0000, false detections 0.0000 and class accuracy 1.0000 in every run, level and site.

### 9:1 random split (2 seeds)

Localization, |error| along u (in-plane)

| level | L1 | L2 | L3 | L4 | L5 | all |
|---|---|---|---|---|---|---|
| clean | 0.57 / 0.43 | 0.64 / 0.46 | 0.59 / 0.45 | 0.69 / 0.55 | 0.69 / 0.53 | 0.64 / 0.49 |
| N100 | 1.18 / 0.98 | 1.11 / 0.93 | 1.12 / 0.98 | 1.15 / 1.11 | 1.18 / 1.10 | 1.15 / 1.02 |
| N316 | 0.93 / 0.79 | 0.89 / 0.73 | 0.89 / 0.77 | 0.87 / 0.71 | 0.93 / 0.78 | 0.90 / 0.76 |
| N1000 | 0.75 / 0.65 | 0.75 / 0.57 | 0.73 / 0.62 | 0.79 / 0.67 | 0.83 / 0.66 | 0.77 / 0.64 |
| T10 | 0.88 / 0.87 | 0.82 / 0.72 | 0.80 / 0.74 | 0.81 / 0.76 | 0.91 / 0.85 | 0.85 / 0.79 |
| T20 | 0.91 / 0.75 | 0.90 / 0.73 | 0.82 / 0.71 | 0.85 / 0.81 | 0.84 / 0.74 | 0.87 / 0.75 |
| T30 | 0.80 / 0.76 | 0.78 / 0.63 | 0.83 / 0.76 | 0.83 / 0.65 | 0.88 / 0.74 | 0.82 / 0.71 |
| T40 | 0.95 / 0.83 | 0.98 / 0.76 | 1.03 / 0.89 | 1.01 / 0.91 | 1.07 / 0.90 | 1.01 / 0.86 |
| T50 | 1.05 / 0.81 | 0.97 / 0.87 | 0.94 / 0.82 | 1.01 / 0.92 | 1.03 / 0.95 | 1.00 / 0.88 |
| all | 0.92 / 0.81 | 0.89 / 0.75 | 0.88 / 0.79 | 0.90 / 0.82 | 0.95 / 0.84 | 0.91 / 0.80 |

Localization, |error| along n (c-axis)

| level | L1 | L2 | L3 | L4 | L5 | all |
|---|---|---|---|---|---|---|
| clean | 0.56 / 0.50 | 0.54 / 0.46 | 0.47 / 0.47 | 0.54 / 0.47 | 0.54 / 0.45 | 0.53 / 0.47 |
| N100 | 1.02 / 0.91 | 1.08 / 0.99 | 1.00 / 0.89 | 1.07 / 0.96 | 1.15 / 1.02 | 1.06 / 0.96 |
| N316 | 0.80 / 0.70 | 0.80 / 0.71 | 0.77 / 0.70 | 0.79 / 0.72 | 0.81 / 0.73 | 0.79 / 0.71 |
| N1000 | 0.61 / 0.58 | 0.63 / 0.54 | 0.60 / 0.56 | 0.63 / 0.56 | 0.61 / 0.50 | 0.62 / 0.55 |
| T10 | 0.79 / 0.75 | 0.81 / 0.74 | 0.83 / 0.81 | 0.82 / 0.72 | 0.80 / 0.70 | 0.81 / 0.74 |
| T20 | 0.71 / 0.63 | 0.78 / 0.69 | 0.74 / 0.71 | 0.70 / 0.67 | 0.75 / 0.69 | 0.74 / 0.68 |
| T30 | 0.70 / 0.65 | 0.71 / 0.70 | 0.64 / 0.62 | 0.68 / 0.65 | 0.69 / 0.64 | 0.68 / 0.65 |
| T40 | 0.84 / 0.77 | 0.87 / 0.85 | 0.81 / 0.78 | 0.89 / 0.92 | 0.91 / 0.87 | 0.86 / 0.84 |
| T50 | 0.91 / 0.84 | 0.87 / 0.80 | 0.78 / 0.68 | 0.88 / 0.78 | 0.99 / 0.94 | 0.88 / 0.82 |
| all | 0.79 / 0.74 | 0.81 / 0.76 | 0.76 / 0.73 | 0.80 / 0.76 | 0.83 / 0.78 | 0.80 / 0.75 |

Distance, |predicted - GT|

| level | in-plane | out-of-plane | vdW | L1-L2 | L2-L3 | L3-L4 | L4-L5 |
|---|---|---|---|---|---|---|---|
| clean | 0.49 / 0.43 | 0.49 / 0.43 | 0.51 / 0.40 | 0.48 / 0.45 | 0.50 / 0.43 | 0.46 / 0.41 | 0.50 / 0.41 |
| N100 | 1.01 / 0.88 | 0.93 / 0.83 | 1.03 / 0.92 | 0.95 / 0.86 | 0.92 / 0.81 | 0.89 / 0.74 | 0.97 / 0.91 |
| N316 | 0.74 / 0.65 | 0.67 / 0.60 | 0.76 / 0.66 | 0.67 / 0.58 | 0.66 / 0.58 | 0.66 / 0.58 | 0.70 / 0.65 |
| N1000 | 0.62 / 0.52 | 0.57 / 0.50 | 0.55 / 0.47 | 0.52 / 0.48 | 0.61 / 0.53 | 0.56 / 0.48 | 0.58 / 0.51 |
| T10 | 0.75 / 0.67 | 0.70 / 0.63 | 0.75 / 0.67 | 0.71 / 0.68 | 0.72 / 0.66 | 0.68 / 0.60 | 0.69 / 0.60 |
| T20 | 0.72 / 0.62 | 0.66 / 0.58 | 0.65 / 0.58 | 0.66 / 0.55 | 0.69 / 0.63 | 0.64 / 0.57 | 0.64 / 0.58 |
| T30 | 0.63 / 0.57 | 0.61 / 0.58 | 0.69 / 0.62 | 0.58 / 0.59 | 0.64 / 0.59 | 0.60 / 0.53 | 0.64 / 0.59 |
| T40 | 0.80 / 0.75 | 0.73 / 0.74 | 0.86 / 0.80 | 0.73 / 0.73 | 0.69 / 0.66 | 0.70 / 0.70 | 0.80 / 0.86 |
| T50 | 0.87 / 0.79 | 0.78 / 0.69 | 0.86 / 0.82 | 0.79 / 0.70 | 0.74 / 0.65 | 0.75 / 0.63 | 0.83 / 0.78 |
| all | 0.75 / 0.69 | 0.70 / 0.65 | 0.76 / 0.71 | 0.69 / 0.66 | 0.70 / 0.64 | 0.67 / 0.61 | 0.72 / 0.70 |

Outer Se, |error along n|: L1 0.79 / 0.74, L5 0.83 / 0.78, L1+L5 0.81 / 0.76

### 5-fold CV (5 folds)

Localization, |error| along u (in-plane)

| level | L1 | L2 | L3 | L4 | L5 | all |
|---|---|---|---|---|---|---|
| clean | 0.62 / 0.52 | 0.67 / 0.53 | 0.61 / 0.50 | 0.69 / 0.56 | 0.65 / 0.55 | 0.65 / 0.53 |
| N100 | 1.25 / 1.08 | 1.20 / 1.04 | 1.17 / 1.06 | 1.28 / 1.12 | 1.23 / 1.07 | 1.23 / 1.07 |
| N316 | 0.94 / 0.83 | 0.92 / 0.76 | 0.91 / 0.80 | 0.94 / 0.78 | 0.95 / 0.83 | 0.93 / 0.80 |
| N1000 | 0.77 / 0.66 | 0.79 / 0.64 | 0.79 / 0.66 | 0.86 / 0.70 | 0.80 / 0.67 | 0.80 / 0.67 |
| T10 | 0.85 / 0.76 | 0.83 / 0.69 | 0.83 / 0.76 | 0.90 / 0.80 | 0.91 / 0.81 | 0.87 / 0.77 |
| T20 | 0.90 / 0.79 | 0.91 / 0.75 | 0.87 / 0.76 | 0.94 / 0.79 | 0.89 / 0.78 | 0.90 / 0.77 |
| T30 | 0.93 / 0.86 | 0.94 / 0.81 | 0.94 / 0.85 | 0.99 / 0.84 | 0.94 / 0.83 | 0.95 / 0.84 |
| T40 | 0.99 / 0.89 | 0.97 / 0.83 | 0.98 / 0.89 | 1.06 / 0.93 | 1.02 / 0.92 | 1.00 / 0.89 |
| T50 | 1.04 / 0.97 | 1.00 / 0.92 | 0.95 / 0.89 | 1.00 / 0.92 | 1.00 / 0.95 | 1.00 / 0.93 |
| all | 0.94 / 0.86 | 0.93 / 0.81 | 0.92 / 0.84 | 0.98 / 0.86 | 0.95 / 0.86 | 0.94 / 0.85 |

Localization, |error| along n (c-axis)

| level | L1 | L2 | L3 | L4 | L5 | all |
|---|---|---|---|---|---|---|
| clean | 0.51 / 0.46 | 0.50 / 0.45 | 0.46 / 0.42 | 0.54 / 0.49 | 0.51 / 0.46 | 0.50 / 0.46 |
| N100 | 1.14 / 1.01 | 1.16 / 1.01 | 1.11 / 1.00 | 1.15 / 1.03 | 1.15 / 1.03 | 1.14 / 1.02 |
| N316 | 0.86 / 0.81 | 0.85 / 0.76 | 0.82 / 0.75 | 0.87 / 0.78 | 0.85 / 0.76 | 0.85 / 0.77 |
| N1000 | 0.70 / 0.65 | 0.68 / 0.59 | 0.66 / 0.61 | 0.70 / 0.61 | 0.70 / 0.62 | 0.69 / 0.62 |
| T10 | 0.79 / 0.74 | 0.78 / 0.72 | 0.77 / 0.76 | 0.83 / 0.75 | 0.80 / 0.75 | 0.79 / 0.74 |
| T20 | 0.78 / 0.78 | 0.79 / 0.73 | 0.77 / 0.73 | 0.81 / 0.75 | 0.79 / 0.74 | 0.79 / 0.75 |
| T30 | 0.84 / 0.82 | 0.86 / 0.82 | 0.81 / 0.78 | 0.85 / 0.80 | 0.83 / 0.79 | 0.84 / 0.81 |
| T40 | 0.92 / 0.87 | 0.90 / 0.83 | 0.86 / 0.84 | 0.90 / 0.88 | 0.92 / 0.88 | 0.90 / 0.86 |
| T50 | 0.96 / 0.90 | 0.93 / 0.87 | 0.88 / 0.83 | 0.93 / 0.87 | 0.94 / 0.85 | 0.92 / 0.87 |
| all | 0.86 / 0.83 | 0.85 / 0.80 | 0.82 / 0.79 | 0.86 / 0.81 | 0.86 / 0.81 | 0.85 / 0.81 |

Distance, |predicted - GT|

| level | in-plane | out-of-plane | vdW | L1-L2 | L2-L3 | L3-L4 | L4-L5 |
|---|---|---|---|---|---|---|---|
| clean | 0.49 / 0.42 | 0.49 / 0.43 | 0.52 / 0.45 | 0.48 / 0.44 | 0.47 / 0.41 | 0.51 / 0.45 | 0.49 / 0.44 |
| N100 | 1.05 / 0.91 | 0.98 / 0.88 | 1.02 / 0.88 | 0.98 / 0.87 | 0.98 / 0.89 | 0.98 / 0.87 | 0.98 / 0.89 |
| N316 | 0.78 / 0.68 | 0.73 / 0.65 | 0.76 / 0.66 | 0.72 / 0.64 | 0.72 / 0.64 | 0.74 / 0.65 | 0.73 / 0.67 |
| N1000 | 0.64 / 0.54 | 0.61 / 0.54 | 0.65 / 0.58 | 0.61 / 0.53 | 0.62 / 0.54 | 0.62 / 0.54 | 0.61 / 0.54 |
| T10 | 0.74 / 0.66 | 0.71 / 0.66 | 0.74 / 0.67 | 0.70 / 0.64 | 0.70 / 0.66 | 0.72 / 0.67 | 0.71 / 0.66 |
| T20 | 0.74 / 0.64 | 0.70 / 0.64 | 0.72 / 0.66 | 0.68 / 0.63 | 0.70 / 0.64 | 0.71 / 0.65 | 0.70 / 0.63 |
| T30 | 0.77 / 0.72 | 0.73 / 0.69 | 0.75 / 0.70 | 0.72 / 0.68 | 0.73 / 0.69 | 0.73 / 0.67 | 0.73 / 0.71 |
| T40 | 0.81 / 0.75 | 0.77 / 0.72 | 0.80 / 0.71 | 0.77 / 0.72 | 0.77 / 0.70 | 0.77 / 0.72 | 0.76 / 0.75 |
| T50 | 0.85 / 0.78 | 0.78 / 0.73 | 0.83 / 0.75 | 0.79 / 0.73 | 0.77 / 0.73 | 0.79 / 0.72 | 0.78 / 0.73 |
| all | 0.78 / 0.72 | 0.74 / 0.69 | 0.77 / 0.70 | 0.73 / 0.68 | 0.73 / 0.69 | 0.74 / 0.69 | 0.74 / 0.70 |

Outer Se, |error along n|: L1 0.86 / 0.83, L5 0.86 / 0.81, L1+L5 0.86 / 0.82

### 50 nm holdout (2 seeds)

Localization, |error| along u (in-plane)

| level | L1 | L2 | L3 | L4 | L5 | all |
|---|---|---|---|---|---|---|
| clean | 0.58 / 0.48 | 0.68 / 0.54 | 0.58 / 0.48 | 0.64 / 0.54 | 0.62 / 0.55 | 0.62 / 0.52 |
| N100 | 1.40 / 1.20 | 1.37 / 1.25 | 1.26 / 1.16 | 1.31 / 1.17 | 1.33 / 1.25 | 1.33 / 1.21 |
| N316 | 1.08 / 0.95 | 0.97 / 0.80 | 0.95 / 0.85 | 0.98 / 0.85 | 1.06 / 0.92 | 1.01 / 0.88 |
| N1000 | 0.76 / 0.64 | 0.79 / 0.67 | 0.79 / 0.72 | 0.77 / 0.65 | 0.73 / 0.59 | 0.76 / 0.66 |
| T50 | 1.05 / 0.98 | 1.01 / 0.93 | 0.97 / 0.92 | 0.99 / 0.92 | 1.03 / 0.97 | 1.01 / 0.94 |
| all | 1.05 / 0.98 | 1.01 / 0.93 | 0.97 / 0.92 | 0.99 / 0.92 | 1.03 / 0.97 | 1.01 / 0.94 |

Localization, |error| along n (c-axis)

| level | L1 | L2 | L3 | L4 | L5 | all |
|---|---|---|---|---|---|---|
| clean | 0.53 / 0.46 | 0.50 / 0.45 | 0.48 / 0.39 | 0.56 / 0.50 | 0.53 / 0.45 | 0.52 / 0.45 |
| N100 | 1.26 / 1.14 | 1.25 / 1.14 | 1.17 / 1.03 | 1.25 / 1.13 | 1.27 / 1.10 | 1.24 / 1.11 |
| N316 | 0.97 / 0.86 | 0.95 / 0.83 | 0.92 / 0.87 | 0.96 / 0.87 | 0.95 / 0.82 | 0.95 / 0.85 |
| N1000 | 0.73 / 0.65 | 0.71 / 0.62 | 0.70 / 0.62 | 0.73 / 0.60 | 0.74 / 0.61 | 0.72 / 0.62 |
| T50 | 0.96 / 0.91 | 0.94 / 0.89 | 0.91 / 0.87 | 0.96 / 0.90 | 0.95 / 0.88 | 0.94 / 0.89 |
| all | 0.96 / 0.91 | 0.94 / 0.89 | 0.91 / 0.87 | 0.96 / 0.90 | 0.95 / 0.88 | 0.94 / 0.89 |

Distance, |predicted - GT|

| level | in-plane | out-of-plane | vdW | L1-L2 | L2-L3 | L3-L4 | L4-L5 |
|---|---|---|---|---|---|---|---|
| clean | 0.49 / 0.42 | 0.49 / 0.43 | 0.55 / 0.51 | 0.51 / 0.47 | 0.46 / 0.40 | 0.48 / 0.42 | 0.49 / 0.42 |
| N100 | 1.13 / 1.00 | 1.04 / 0.93 | 1.13 / 0.95 | 1.03 / 0.94 | 1.07 / 0.98 | 1.03 / 0.89 | 1.04 / 0.91 |
| N316 | 0.87 / 0.76 | 0.80 / 0.71 | 0.82 / 0.72 | 0.79 / 0.71 | 0.79 / 0.71 | 0.82 / 0.73 | 0.80 / 0.71 |
| N1000 | 0.63 / 0.55 | 0.61 / 0.55 | 0.65 / 0.54 | 0.62 / 0.56 | 0.62 / 0.53 | 0.62 / 0.54 | 0.60 / 0.56 |
| T50 | 0.86 / 0.80 | 0.80 / 0.75 | 0.84 / 0.76 | 0.79 / 0.75 | 0.80 / 0.76 | 0.81 / 0.74 | 0.80 / 0.74 |
| all | 0.86 / 0.80 | 0.80 / 0.75 | 0.84 / 0.76 | 0.79 / 0.75 | 0.80 / 0.76 | 0.81 / 0.74 | 0.80 / 0.74 |

Outer Se, |error along n|: L1 0.96 / 0.91, L5 0.95 / 0.88, L1+L5 0.96 / 0.89

## Known limitations
- All 1000 images come from one simulated structure, so train and test share the same (rigid) crystal; the split is random, not by structure. The ~1 pm errors measure how well the network reproduces this crystal, and the network can exploit the fixed lattice prior. Expect larger errors on other structures, real strain/displacement, or the official images.
- Errors are reported as absolute values, so they cannot show in which direction columns (for example outer Se) are displaced; the signed per-column errors remain in `eval_columns.csv`.
- Few seeds; CIs in `eval_summary.csv` are image-cluster bootstraps of the mean |error| for one split.
- Detection rate is position-only (0.5 A tolerance); class errors would appear in the confusion matrix (none occurred). Localization uses all matched columns.
- Edge columns within 0.8 A of the border are excluded from detection/localization statistics. Pairs involving them are counted in `n_edge`.
- `--predict-image` (resampling, windowing, stitching) was tested only for plumbing on a synthetic tiled image with a tiny untrained model, not for accuracy at 0.08 A/px. The model has not seen other pixel sizes, noise levels or backgrounds.
- The 300-step `smoke` model appears in `--summary`; it is not a baseline.

## 5-fold cross-validation (8:2)
Stratified (thickness x group) 5-fold, each image in exactly one test fold; 10% of the other images used for early stopping; seed 1 per fold (`jobs/cv.sh`, `--cv-summary`, per-fold values in `results/cv_summary.csv`). Tables are in the Results section above.

## Leakage audit (`jobs/leak_tests.py`, `jobs/crlb.py`)
The pm figures in this section are standard deviations of the signed errors (computed before the switch to absolute errors); they are not mean |error|.
- **Split integrity:** in all 8 models' `split.json`, train/val/test are disjoint and cover all 1000 images; no exact or near-view duplicates between them (`dup_analysis/`). Evaluation only feeds `split.json["test"]` images to the network; validation (early stopping) and test errors agree (1.25 vs 1.19 pm), so there is no selection effect.
- **Generalization gap:** seed-1 model, 100 images each: train std 0.59/0.54 pm (u/n) vs val 1.25/1.24 vs test 1.19/1.10 pm. The network fits the training images about 2x better than unseen ones (mild overfitting), but the unseen error is still ~1 pm.
- **Locality (masking test):** with the left half of a test image replaced by pixel-shuffled noise, detection of columns 0-40 px inside the masked half falls to 26%, and to ~3% beyond that (position errors 15-28 pm when found); pure-noise images give no columns. The network does not hallucinate a memorized lattice into regions without signal. Visible columns >20 px from the mask keep 1.4 pm (vs 1.2 pm unmasked).
- **Why 1 pm is possible (rough Cramer-Rao estimate):** from the image noise and column contrast, a single isolated column should be localizable only to about 3 pm (clean), 11 pm (N1000), 18 pm (N316) and 28 pm (N100) (sigma_x ~ 0.8 sigma_noise/A px; amplitude and noise estimated crudely, so treat as +-2x). The network beats this by 10-20x at low dose. It can only do so by pooling evidence from many columns: the labels are an affine (rotation/scale/shear/shift) copy of one rigid lattice, so ~100 columns constrain a handful of parameters. Consistent with this, the errors of neighbouring columns are correlated (mean +0.48), and only 7% (translation) / 23% (affine) of the squared error is image-wide.
- **Conclusion:** no train/test leakage found. The numbers are a real measurement of "recover the rigid-lattice labels", not of independent per-column precision. A model that effectively fits the lattice will under-report any local deviation from it (for example a genuinely displaced outer Se) - the baseline can not show it can measure such deviations. That needs test data with known injected local displacements.
