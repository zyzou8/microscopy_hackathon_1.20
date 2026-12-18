# Accurate Interatomic Distance Measurement in STEM Images of Quintuple-Layer Materials by Deep Learning

Microscopy Hackathon 3 · Challenge 1.20 · Dec 17, 2026

Yuxi Zhang¹, Zhuoyang Zou²

¹Department of Materials Science and Engineering, The Pennsylvania State University, University Park, PA 16802, USA  
²Department of Computer Science and Engineering, The Pennsylvania State University, University Park, PA 16802, USA  
Corresponding author: yuxi@psu.edu

Two-page project summary: [`docs/summary_2page.pdf`](docs/summary_2page.pdf) · Slides: [`docs/slides.pdf`](docs/slides.pdf)

## Abstract

Quantitative measurement of interatomic distances in high-angle annular dark-field (HAADF) STEM images underpins the analysis of strain, polarization and interlayer coupling in layered ferroelectrics such as In₂Se₃ [1], where the relevant structural changes amount to a few picometers. Conventional localization by per-column two-dimensional Gaussian fitting assumes that the intensity profile of each column is isolated. Within a quintuple layer (QL), closely spaced columns of different atomic number overlap, and the assumption fails. In this study, we benchmark U-Net-based column localization against Atomap [2] Gaussian refinement on 1000 simulated HAADF-STEM images of β-In₂Se₃ [100] with known atomic positions, scoring both methods with the same Hungarian matching (0.5 Å tolerance) and distance evaluation. The U-Net detects all columns and measures in-plane, intra-QL and van der Waals (vdW) distances with a mean absolute error of 0.73–0.78 pm and no measurable bias. In contrast, Atomap Gaussian fitting displaces the outer Se columns by 4.1 pm toward their In neighbors, which shortens the Se–In spacings by about 5 pm and widens the vdW gap by 7.4 pm. Initializing Atomap at the ground-truth positions gives the same bias pattern. In QL materials, the error of per-column Gaussian fitting therefore comes mainly from overlapping neighbors, not from noise. U-Net localization offers an unbiased alternative to Gaussian fitting for picometer-scale distance metrology in QL materials, with potential application to polarization mapping in vdW ferroelectrics.

## Methods

**Data.** We used the 1000 simulated HAADF-STEM images provided for Challenge 1.20 (abTEM multislice [3], β-In₂Se₃ [100], 256 × 256 px at 0.0992 Å px⁻¹, thickness 10–50 nm; 100 noise-free images and 900 with a dose of ≈100–1000 e⁻ px⁻¹), with the structural column positions as ground truth (Figure 1).

**U-Net.** We adapted the challenge’s SrTiO₃ U-Net example [4] (7.8 M parameters) to predict one Gaussian heatmap per site (In, outer Se, central Se), from which column positions are obtained by peak finding with sub-pixel refinement. Each image was evaluated by a model that had not seen it during training (stratified 5-fold cross-validation); a separate model trained on 10–40 nm images was tested on all 50 nm images.

**Atomap.** We applied the Atomap tutorial workflow [2] (peak finding, center-of-mass and 2D Gaussian refinement), in two configurations: the standard workflow, in which Atomap detects the columns itself, and a ground-truth initialized variant, in which the refinement starts at the ground-truth column positions to isolate the bias of the fit itself.

**Evaluation.** Predicted and true columns were paired one-to-one by Hungarian matching within 0.5 Å. In-plane, out-of-plane and vdW distances were computed in each image’s layer frame. We report the mean absolute error ± s.d. and the signed bias with 95% confidence intervals from bootstrap resampling over images.

![Figure 1](figures/fig1_overview_layers.png)

**Figure 1.** Left: simulated HAADF-STEM image of β-In₂Se₃ [100] (noise-free, 30 nm) with In (○), outer Se (△) and central Se (□) columns and the layers L1–L5 of one QL. Right: mean shift of each layer along c over all 1000 images for ground-truth initialized Atomap and for the U-Net.

## Results

Table 1 and Figure 2 summarize the errors over N = 1000 images (215,478 matched column pairs for the U-Net). The U-Net finds every column with no false detections and assigns each to its correct site. It is 3–14× more accurate than Atomap for every distance type, and its signed bias stays within ±0.06 pm (95% CI) for all distances.

Most of Atomap’s error is a systematic bias (Table 2, Figure 2): its fits pull each outer Se column and its In neighbor toward each other, by about 4 pm and up to 2 pm, respectively. As a result, the outer Se–In spacings (L1–L2, L4–L5) come out about 5 pm too short and the vdW gap 7–9 pm too wide. Initializing Atomap at the ground-truth positions removes its detection errors and reduces its spread 2–4×, but leaves the bias unchanged within 1.5 pm. The bias therefore comes from the fit itself: the single Gaussian fitted to each column also absorbs the probe tail of its closely spaced neighbor. The outer Se shift appears at every dose and thickness (2.9–5.8 pm, largest at 10 nm), while the U-Net shows none and keeps ≈1 pm accuracy on unseen 50 nm specimens. In its standard workflow, Atomap also misses 7.7% of columns and returns 0.12 false peaks per true column.

**Table 1.** Detection and absolute distance errors over all 1000 images.

| Metric (all 1000 images) | U-Net | Atomap (ground-truth initialized) | Atomap (standard workflow) |
| --- | --- | --- | --- |
| Detection rate (recall) | 100% | 100% (given) | 92.3% |
| False peaks per true column | 0 | 0 (given) | 0.12 |
| **Absolute error (pm): mean \|measured − true\| ± s.d. (lower is better)** |  |  |  |
| In-plane | 0.78 ± 0.72 | 2.26 ± 1.94 | 6.73 ± 8.25 |
| L1–L2 spacing (outer Se–In) | 0.73 ± 0.68 | 5.70 ± 4.41 | 8.86 ± 9.34 |
| L2–L3 spacing (In–central Se) | 0.73 ± 0.69 | 2.67 ± 2.06 | 8.20 ± 9.59 |
| L3–L4 spacing (central Se–In) | 0.74 ± 0.69 | 2.52 ± 1.93 | 8.02 ± 9.33 |
| L4–L5 spacing (In–outer Se) | 0.74 ± 0.70 | 5.26 ± 4.31 | 8.59 ± 9.24 |
| vdW gap | 0.77 ± 0.70 | 9.05 ± 7.41 | 10.70 ± 10.59 |

**Table 2.** Systematic bias over all 1000 images: the mean signed error of each column shift and spacing (positive = shift in the direction named, or spacing too long). Table 1 gives the size of the errors.

| Systematic bias (pm): mean signed error | U-Net | Atomap (ground-truth initialized) | Atomap (standard workflow) |
| --- | --- | --- | --- |
| Outer Se (L1) shift toward In | 0.00 | +4.57 | +4.26 |
| In shift toward outer Se, L2 | +0.02 | +1.08 | +1.94 |
| Central Se (L3) shift along c | +0.03 | +0.64 | +0.84 |
| In shift toward outer Se, L4 | −0.03 | +0.76 | +1.41 |
| Outer Se (L5) shift toward In | −0.01 | +4.23 | +3.89 |
| L1–L2 spacing | −0.01 | −5.42 | −5.65 |
| L4–L5 spacing | +0.04 | −4.81 | −4.74 |
| vdW gap | +0.02 | +8.85 | +7.38 |

![Figure 2](figures/fig2_distance_errors_box.png)

**Figure 2.** Signed distance errors over all 1000 images. For each pair of matched columns, error = distance between the two predicted positions − distance between their true positions, measured along the layer for in-plane and along c for L1–L2 … L4–L5 and the vdW gap. Box = middle 50% of pair errors, line = mean, whiskers = 5th–95th percentile of all pairs; dots = 400 randomly sampled pairs per box (28 of the 7,200 dots, all from Atomap, lie beyond −40 to +45 pm and are not shown). Atomap shortens the outer Se–In spacings and widens the vdW gap; the U-Net stays centered on zero.

### Additional figures (from the slides)

![Example predictions](figures/example_predictions.jpg)

**Example U-Net predictions** on images held out from training: noise-free (30 nm), moderate noise (50 nm, ≈230 e⁻ px⁻¹) and high noise (50 nm, ≈100 e⁻ px⁻¹). Circles mark the true column positions and crosses the U-Net predictions. The offset between them (<1 pm on average) is far smaller than one pixel (9.9 pm) and is not visible at this scale.

![Absolute distance errors](figures/abs_error_box.jpg)

**Absolute distance errors** over all 1000 images, the distribution behind Table 1. Box = 25th–75th percentile, line = mean, whiskers = 5th–95th percentile; dots = 400 randomly sampled pairs per box (34 of 7,200 dots beyond the axis range are not shown).

## Limitations and outlook

This proof of concept uses a single defect-free simulated structure. The U-Net’s precision, up to 18× below the single-column Cramér–Rao estimate, and the correlated errors of neighboring columns (r = 0.48) suggest that it exploits the rigid lattice, so its accuracy on other structures, defects and experimental images is not yet established. Atomap used its default single-Gaussian refinement; joint fitting of neighboring columns [5] may reduce its bias. Once validated on experimental images, U-Net localization could enable unbiased picometer-scale mapping of polarization and strain in vdW ferroelectrics. Our open code, trained models and test set could also serve as a benchmark against which new column-localization methods for QL materials can be tested.

**Code and data availability.** Training and inference code, the Atomap evaluation, the shared distance-scoring code and per-column results: this repository (per-column results in [`per_column_results/`](per_column_results/)).

## References

1. Ding, W. et al. Prediction of intrinsic two-dimensional ferroelectrics in In₂Se₃ and other III₂-VI₃ van der Waals materials. *Nat. Commun.* 8, 14956 (2017).
2. Nord, M. et al. Atomap: a new software tool for the automated analysis of atomic resolution images using two-dimensional Gaussian fitting. *Adv. Struct. Chem. Imaging* 3, 9 (2017).
3. Madsen, J. & Susi, T. The abTEM code: transmission electron microscopy from first principles. *Open Res. Eur.* 1, 24 (2021).
4. Ronneberger, O., Fischer, P. & Brox, T. U-Net: convolutional networks for biomedical image segmentation. *MICCAI 2015*, LNCS 9351, 234–241 (2015).
5. De Backer, A. et al. StatSTEM: an efficient approach for accurate and precise model-based quantification of atomic resolution electron microscopy images. *Ultramicroscopy* 171, 104–116 (2016).

---

# Code and data

This repository holds the training and inference code, the Atomap evaluation, the shared distance-scoring code and the per-column results behind the numbers above. Detailed per-layer, per-dose tables for all three U-Net protocols (9:1 split, 5-fold CV, 50 nm holdout) and a train/test leakage audit are in [`README_baseline.md`](README_baseline.md). `figures/fig4_precision_vs_limit.png` compares the error with the rough Cramér–Rao single-column limit.

## Data files

`datasets_In2Se3/N1000_clean10_low0_high90/`: 1000 simulated 256×256 images, 0.099172 Å/px, 100 noise-free + 900 noisy
(dose 98–981 e/px), thickness 10/20/30/40/50 nm (200 each), ~100 columns per image.
`labels.csv`, `meta.csv` and `recipe.json` are in the repo. The `images/` folder (1000 TIFFs, 251 MB) is not: copy it from the challenge data.

Dose levels used in all tables: `clean`, `N100` (<178 e/px), `N316` (178–562), `N1000` (≥562). Thickness levels: `T10`–`T50`.

## Repository layout

| Path | Contents |
|---|---|
| `In2Se3_unet.py` | Main script: data loading, 3-class U-Net, training, peak finding, evaluation, plots, large-image inference |
| `STO_unet.py` | Original SrTiO₃ script it was adapted from. Every change is listed in [`CHANGES.md`](CHANGES.md) |
| `atomap_eval.py` | Atomap baseline (`own` = standard workflow, `oracle` = ground-truth initialized), scored with the same code |
| `compare_methods.py` | U-Net vs Atomap: bias, std, 95% CI, detection → `In2Se3_runs/results/methods_*.csv` |
| `dist_stats.py`, `dist_sample.py` | Distance-error quantiles and samples for the box chart |
| `figures/` | Final figures and the scripts that draw them (`make_figs.py`, `make_boxplot.py`). `fig3_outerSe_pull.png` (outer-Se shift vs dose and thickness) and `fig4_precision_vs_limit.png` (precision vs the Cramér–Rao single-column limit) are supporting figures |
| `per_column_results/` | Per-column and per-pair errors for every image and method (U-Net CV folds and 50 nm holdout, Atomap standard workflow and ground-truth initialized), gzipped CSVs with a README |
| `docs/summary_2page.pdf`, `docs/slides.pdf` | Two-page project summary and presentation slides (PDF) |
| `jobs/` | Slurm scripts (`all.sh`, `cv.sh`, `hold50.sh`, `atomap.sh`, …) and analysis scripts (leakage tests, CRLB estimate, duplicate check, per-image figures) |
| `In2Se3_runs/models/<run>/seed*/` | Per model: `config.json`, `split.json`, `train_log.csv`, `eval_{summary,columns,distances}.csv`, figures. Weights (`model.pt`, 30 MB each) are not in the repo |
| `In2Se3_runs/results/` | Aggregated tables: `comparison.csv`, `cv_summary.csv`, `methods_signed.csv`, `methods_detection.csv`, `dist_*.csv` |
| `dup_analysis/` | Near-duplicate check between train and test images |
| `human_eval/index.csv` | Per-image error table, worst first. The 1000 per-image PNGs are regenerated by `jobs/human_eval.py` |
| `README_baseline.md` | Detailed per-layer, per-level tables for all three protocols, plus known limitations and the leakage audit |

## Implementation details

- **Model:** U-Net, 4 levels, 32 base channels, 7.76 M parameters. Three output heatmaps, one per site (Gaussian targets, σ = 0.4 Å).
  MSE loss, AdamW (lr 1e-3), batch 16, flip augmentation, bf16, early stopping on a validation split. Original hyperparameters, no tuning.
- **Peaks:** per-channel local maxima (threshold 0.2, min distance 1.4 Å) with parabolic sub-pixel refinement, then cross-channel NMS (1.0 Å).
  Flip-averaged prediction at test time.
- **Evaluation:** matching tolerance 0.5 Å, columns within 0.8 Å of the edge excluded. Errors are decomposed in a per-image layer frame
  (u = in-plane, n = c-axis, layers L1–L5 per quintuple layer). Distances reported: in-plane, out-of-plane (L1–L2 … L4–L5) and vdW gap.
- **Protocols:** 9:1 stratified random split (2 seeds), 5-fold CV (stratified by thickness × dose), and a 50 nm thickness holdout (2 seeds).

## Reproducing

Requirements: Python 3.11, PyTorch (CUDA), numpy, scipy, matplotlib, tifffile, Pillow, pandas. Atomap runs in a separate
environment with `atomap` and `hyperspy`. The Slurm scripts contain cluster-specific paths and account names: edit them first.

```bash
python In2Se3_unet.py --check                     # validate dataset and layer frames
python In2Se3_unet.py --train --seed 1            # train on the 9:1 split, then evaluate on its test set
python In2Se3_unet.py --train --fold 0            # one 5-fold CV fold (0..4), see jobs/cv.sh
python In2Se3_unet.py --train --test-thickness 50 --seed 1   # 50 nm holdout -> models/<dataset>__hold50nm
python In2Se3_unet.py --eval-all                  # (re)evaluate all trained models
python In2Se3_unet.py --summary                   # -> In2Se3_runs/results/comparison.csv
python In2Se3_unet.py --cv-summary                # -> In2Se3_runs/results/cv_summary.csv
python In2Se3_unet.py --plot --model N1000_clean10_low0_high90/seed1

python atomap_eval.py --mode own --shard 0 --n-shards 40    # or run jobs/atomap.sh as an array; also --mode oracle
python atomap_eval.py --mode own --merge
python compare_methods.py                          # U-Net vs Atomap tables
python dist_stats.py && python dist_sample.py      # inputs for the box chart

# Apply a trained model to a large image of any pixel size
python In2Se3_unet.py --predict-image big.tif --pixel-A 0.08 --model N1000_clean10_low0_high90/seed1 --out pred.csv
```

`--predict-image` has only been checked end to end on a synthetic image, not for accuracy.
