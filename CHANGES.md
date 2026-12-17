# CHANGES: STO_unet.py -> In2Se3_unet.py

Same structure, flags, training loop, flip-averaging TTA, `match()`, version numbers (TRAIN 1, EVAL 3, not bumped: no earlier In2Se3 results exist) and `--tag` guard.
The baseline uses the original hyperparameters (mse, sigma_gt 0.4 A, lr 1e-3, batch 16, patience 12, max 30000 steps). No departures so far.

| # | Function | Change | Why |
|---|---|---|---|
| 1 | constants, `parse` | `DATA_UNET`/`MODELS`/`RESULTS` now under `--data-root` (default `datasets_In2Se3`) and `--out-root` (default `In2Se3_runs`). `PIXEL_A` removed; `pixel_A_of()` reads recipe.json (0.099172) everywhere, incl. heatmap width. `--dataset` defaults to `N1000_clean10_low0_high90`. `EVAL_DEFAULT` is None: default evaluation = the model's held-out test split. `--evalset <folder>` still evaluates an external labelled folder. | New dataset layout; no hard-coded pixel size. |
| 2 | `load_dataset` | Uses only `x_px,y_px`; asserts `x_px_dm - x_px == 0.5` (and y) within 2e-4 (values are rounded to 4 decimals); `_dm` columns never used afterwards. | Mixing conventions gives a 5 pm bias. |
| 3 | `read_frame`, `load_dataset` | Reads `images/img_XXXX.tif` via meta.csv `file`; `images.tif` stack still supported. Count check = n_In+n_Se_outer+n_Se_center (also per site). Points stored as (x, y, site, layer). Korean messages -> English. | Dataset format. |
| 4 | `heatmaps` | (N,3,H,W) float16, one channel per site (In, Se_outer, Se_center), max within a channel. | Three classes. |
| 5 | `split_by_structure` -> `split_stratified` | Fixed-seed (`--split-seed 0`) random split stratified by thickness x group: 9:1 train:test as requested: 10% test, and 9% of all images (10% of the other 90%) held out of training for validation/early stopping, 81% for gradient updates (`--val-frac 0.09`, `--test-frac 0.10`). Saved as `split.json` in each model folder. Test images are never loaded into the training tensors' index sets, never used for early stopping. | No `src_seed` column. |
| 6 | `build_unet` | `out_ch` parameter, default 3; stored in config, read by `load_model`. | Three classes. |
| 7 | `peaks_from_heatmap` | Original finder kept as `peaks_single` (max-pool NMS + parabolic sub-pixel). New wrapper runs it per channel, then cross-channel NMS: highest score wins within `--nms-A` (1.0 A); a peak carries its channel as class. Within-channel `--min-dist-A` default **1.4 A**: smallest same-site column spacing in the labels is 2.86 A (Se_outer; In and Se_center 3.37 A), 1.4 A ~ half of it, so true neighbours never suppress each other (the STO default was 1.5 A for 3.9 A spacing). | Multi-class output. |
| 8 | `lattice_fit`, `disp_slope` | Removed (In is in two layers, not one Bravais lattice; perfect crystal so displacement-from-lattice is meaningless). Replaced by the layer-frame decomposition (`layer_frame`, `gt_pairs`, `analyze_image`). | As specified. |
| 9 | levels, `summary` | Levels: clean, N100/N316/N1000 (edges at log midpoints 178, 562 e/px) plus T10..T50 and all. `IN_RANGE=[clean,N100,N316,N1000]`; gate: min detection >= 0.99 over levels x sites, max false/GT <= 0.01. | No `level` column. |
| 10 | prints | "Sr","TiO" replaced by the three sites; Korean -> English. | |

## New
- Layer frame per image from the ground truth: u = median same-layer neighbour vector, n perpendicular and oriented L1 -> L5; planes = clusters along n (gap 0.6 A); QL boundary where adjacent planes > 2.3 A apart. `--check` validates it on all 1000 images (spacings within 0.15% of the known values; u angle = -rotation_deg to 0.47 deg std).
- Evaluation (`evaluate`): Level 1 detection / false detections / confusion; Level 2 errors along u and n per layer plus outer-Se "toward QL centre" (L1: +n, L5: -n); Level 3 in-plane / out-of-plane (4 layer pairs) / vdW distances with counts of pairs lost to misses (`n_lost`) and to the edge margin (`n_edge`). Files: `eval_columns.csv`, `eval_distances.csv`, `eval_summary.csv`. Detection rate is position-only (class errors are in the confusion matrix); localization uses all matched columns.
- 95% CIs are cluster bootstraps over images (1000 resamples, seed 0) of the mean, because columns and pairs within an image are correlated.
- `--plot`: overlay, n-direction distance map, error histograms for a clean, a lowest-N_e and a 50 nm (N316) test image, plus pooled test-set histograms.
- `--predict-image --pixel-A`: resample (cubic, pixel-area convention) to the training pixel size, 256 px windows with 64 px overlap, centre-weighted stitching, peaks, coordinates mapped back with (x+0.5)/f-0.5. Input is not normalised unless `--normalize`.
- Only the test-split images are passed through the network at evaluation.

## Cross-validation (added after the baseline)
- `--train --fold k --n-folds 5`: stratified (thickness x group) 5-fold split, test = fold k (~200 images, 8:2 train+val:test); 10% of the non-test images (`--val-of-train`) are the validation set for early stopping, the rest train. Models are stored in `<dataset>__fold<k>of5/seed1`, each with its own `split.json`. Hyperparameters unchanged (original defaults), one seed (1) per fold.
- `--cv-summary`: per-fold values and mean +- std over folds from each fold's own test evaluation -> `results/cv_summary.csv`.
- Slurm array: `jobs/cv.sh` (A100, account nua10_cr_default). Every image is in exactly one test fold (checked).

## 50 nm holdout (suggested by the organisers)
- `--train --test-thickness 50`: test = all 200 images of nominal 50 nm (never used in training or validation); validation = 10% (`--val-of-train`) of each thickness x group stratum of 10-40 nm; the rest trains. Models in `<dataset>__hold50nm/seed{1,2}`, original hyperparameters. Job: `jobs/hold50.sh`.

## Absolute errors (requested after the baseline; departs from the signed "bias" in the original task)
- All reported localization, distance and outer-Se errors are now mean |error| and std of |error| (`stat()` takes the absolute value; summary columns `mean_abs_pm`, `std_abs_pm`; EVAL_VERSION 3 -> 4). Figures use |error| with a sequential colour scale.
- Old summaries were rebuilt from the saved per-column / per-pair CSVs (`jobs/resummarize.py`, no retraining or inference). `eval_columns.csv` / `eval_distances.csv` keep the signed values as raw data.
