"""U-Net vs atomap on the same images, from the per-column / per-pair CSVs written by the shared evaluation code.

Reports what the challenge asks for: signed mean error (bias) and std in pm, with 95% CIs from image-cluster bootstraps,
per site / layer, for localization along u (in-plane) and n (c-axis), the outer-Se shift toward its QL centre,
and the in-plane / out-of-plane / vdW distance errors. Mean |error| is added for continuity with README_baseline.md.

U-Net = 5-fold CV models (each image predicted by the model that did not train on it), so every one of the 1000 images
has exactly one U-Net prediction. atomap needs no training and runs on all 1000 images.
"""
import csv
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
M = ROOT / "In2Se3_runs" / "models"
OUT = ROOT / "In2Se3_runs" / "results"
DS = "N1000_clean10_low0_high90"
LEVELS = ["clean", "N100", "N316", "N1000", "T10", "T20", "T30", "T40", "T50", "all"]


def read(p):
    with open(p, newline="") as f:
        return list(csv.DictReader(f))


def methods():
    m = {}
    unet_c, unet_d = [], []
    for k in range(5):
        d = M / f"{DS}__fold{k}of5" / "seed1"
        unet_c += read(d / "eval_columns.csv")
        unet_d += read(d / "eval_distances.csv")
    m["U-Net (5-fold CV)"] = (unet_c, unet_d)
    for mode, lab in (("own", "atomap"), ("oracle", "atomap (from true positions)")):
        d = M / "atomap" / mode
        if (d / "eval_columns.csv").exists():
            m[lab] = (read(d / "eval_columns.csv"), read(d / "eval_distances.csv"))
    return m


def in_level(r, lev):
    if lev == "all":
        return True
    if lev.startswith("T"):
        return round(float(r["thickness_nm"]) / 10) * 10 == int(lev[1:])
    return r["level"] == lev


def ci(vals, ids, rng, B=2000):
    vals, ids = np.asarray(vals, float), np.asarray(ids)
    u, inv = np.unique(ids, return_inverse=True)
    if len(u) < 2:
        return np.nan, np.nan
    s, c = np.bincount(inv, vals), np.bincount(inv)
    k = rng.integers(0, len(u), (B, len(u)))
    m = s[k].sum(1) / c[k].sum(1)
    return tuple(np.percentile(m, [2.5, 97.5]))


def stats(vals, ids, rng):
    v = np.asarray(vals, float)
    ok = np.isfinite(v)
    v, ids = v[ok], np.asarray(ids)[ok]
    if len(v) == 0:
        return dict(n=0, bias=np.nan, std=np.nan, lo=np.nan, hi=np.nan, mabs=np.nan)
    lo, hi = ci(v, ids, rng)
    return dict(n=len(v), bias=v.mean(), std=v.std(), lo=lo, hi=hi, mabs=np.abs(v).mean())


def fnum(x):
    return x if x != "" else "nan"


def main():
    rng = np.random.default_rng(0)
    rows = []
    det = []
    for meth, (C, D) in methods().items():
        for lev in LEVELS:
            cl = [r for r in C if in_level(r, lev)]
            dl = [r for r in D if in_level(r, lev)]
            gt = [r for r in cl if r["status"] in ("TP", "FN")]
            tp = [r for r in cl if r["status"] == "TP"]
            fp = [r for r in cl if r["status"] == "FP"]
            det.append([meth, lev, len(gt), len(tp) / max(len(gt), 1), len(fp) / max(len(gt), 1)])
            for site in ("In", "Se_outer", "Se_center", "all"):
                for lay in ("1", "2", "3", "4", "5", "all"):
                    sel = [r for r in tp if (site == "all" or r["site"] == site) and (lay == "all" or r["layer"] == lay)]
                    if not sel:
                        continue
                    for key, kind in (("err_u_pm", "loc_u"), ("err_n_pm", "loc_n")):
                        s = stats([float(fnum(r[key])) for r in sel], [r["image_id"] for r in sel], rng)
                        rows.append([meth, lev, kind, f"{site}/L{lay}", s])
            for lay in ("1", "5", "both"):
                sel = [r for r in tp if r["site"] == "Se_outer" and (r["layer"] == lay or (lay == "both" and r["layer"] in ("1", "5")))]
                s = stats([float(fnum(r["err_n_toward_centre_pm"])) for r in sel], [r["image_id"] for r in sel], rng)
                rows.append([meth, lev, "outerSe_toward_centre", f"L{lay}", s])
            for item in ("in-plane", "out-of-plane", "vdW", "L1-L2", "L2-L3", "L3-L4", "L4-L5"):
                sel = [r for r in dl if r["status"] == "ok" and (r["pair_type"] == item or (r["pair_type"] == "out-of-plane" and r["pair"] == item))]
                s = stats([float(r["err_pm"]) for r in sel], [r["image_id"] for r in sel], rng)
                rows.append([meth, lev, "dist", item, s])
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "methods_signed.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["method", "level", "kind", "item", "n", "bias_pm", "std_pm", "ci95_lo_pm", "ci95_hi_pm", "mean_abs_pm"])
        for meth, lev, kind, item, s in rows:
            w.writerow([meth, lev, kind, item, s["n"]] + [f"{s[k]:.4f}" for k in ("bias", "std", "lo", "hi", "mabs")])
    with open(OUT / "methods_detection.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["method", "level", "n_gt", "detection_rate", "false_per_gt"])
        for r in det:
            w.writerow(r[:3] + [f"{r[3]:.4f}", f"{r[4]:.4f}"])
    # console summary: the headline numbers
    pick = lambda meth, lev, kind, item: next((s for m_, l_, k_, i_, s in rows if (m_, l_, k_, i_) == (meth, lev, kind, item)), None)
    meths = list(methods().keys())
    print("detection rate / false per GT (all images):")
    for r in det:
        if r[1] == "all":
            print(f"  {r[0]:<30} {r[3]:.4f} / {r[4]:.4f}  (n_gt {r[2]})")
    for kind, item, title in (("outerSe_toward_centre", "Lboth", "outer Se shift toward QL centre (bias +- std [95% CI]) pm"),
                              ("dist", "L1-L2", "L1-L2 distance error"), ("dist", "L2-L3", "L2-L3 distance error"),
                              ("dist", "vdW", "vdW gap error"), ("dist", "in-plane", "in-plane distance error")):
        print(title)
        for lev in ("clean", "N100", "N316", "N1000", "all"):
            line = f"  {lev:<6}"
            for meth in meths:
                s = pick(meth, lev, kind, item)
                if s and s["n"]:
                    line += f" | {meth[:12]:<12} {s['bias']:+6.2f} +- {s['std']:5.2f} [{s['lo']:+.2f},{s['hi']:+.2f}]"
            print(line)


if __name__ == "__main__":
    main()
