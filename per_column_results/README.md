# Per-column results (Challenge 1.20)

Per-column and per-distance errors for all 1000 simulated β-In2Se3 [100] HAADF-STEM images. Every method is scored with the same matching and distance code.

| Folder | Method |
|---|---|
| `unet/cv_fold0` … `cv_fold4` | U-Net, stratified 5-fold cross-validation. Each image appears in exactly one fold's test set |
| `unet/holdout_50nm` | U-Net trained on 10–40 nm images and tested on the 50 nm images |
| `atomap_standard_workflow` | Atomap 0.4.2: its own peak finding (separation 6 px), then 2D Gaussian refinement |
| `atomap_ground_truth_initialized` | Atomap 0.4.2: 2D Gaussian refinement started at the ground-truth positions |

## `eval_columns.csv.gz`: one row per true or predicted column
- `image_id`, `level` (dose bin: N100, N316, N1000 or clean), `thickness_nm`
- `status`: TP (matched), FN (missed) or FP (false peak). Hungarian matching uses a 0.5 Å tolerance.
- `site` (In, Se_outer, Se_center), `layer` (L1–L5), `ql`, `pred_site`
- `x_px`, `y_px`
- `err_x_pm`, `err_y_pm`: position error in image axes, in pm
- `err_u_pm`, `err_n_pm`: position error along the layer and along the layer normal (c), in pm
- `err_n_toward_centre_pm`: the normal error signed toward the QL center
- `score`

## `eval_distances.csv.gz`: one row per neighboring column pair
- `pair_type` (in-plane, out-of-plane or vdW), `pair` (e.g. L1–L2), `col_i`, `col_j`
- `gt_dist_A`, `pred_dist_A`: true and predicted distances, in Å
- `err_pm` = predicted − true distance, in pm
- `status`: `ok` for scored pairs; `edge` for pairs excluded by the 0.8 Å edge margin

All CSVs are gzip-compressed; read them with `pandas.read_csv('eval_columns.csv.gz')` or `gunzip`. Pixel size: 0.099172 Å/px. Code: `In2Se3_unet.py`, `atomap_eval.py` and `compare_methods.py` in this repository.
