"""Per method and distance type: mean |error| and std of |error| (pm), and quantiles of the signed error for box charts.
Same pairs as compare_methods.py: U-Net = 5-fold CV models, atomap own / from true positions, all 1000 images."""
import csv
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
M = ROOT / "In2Se3_runs" / "models"
DS = "N1000_clean10_low0_high90"
srcs = {"U-Net": [M / f"{DS}__fold{k}of5" / "seed1" / "eval_distances.csv" for k in range(5)],
        "Atomap, started at true positions": [M / "atomap" / "oracle" / "eval_distances.csv"],
        "Atomap, own peak finding": [M / "atomap" / "own" / "eval_distances.csv"]}
items = ["in-plane", "L1-L2", "L2-L3", "L3-L4", "L4-L5", "vdW"]
rows = []
for meth, files in srcs.items():
    D = []
    for f in files:
        D += [r for r in csv.DictReader(open(f)) if r["status"] == "ok"]
    for it in items + ["all"]:
        e = np.array([float(r["err_pm"]) for r in D if it == "all" or r["pair_type"] == it or
                      (r["pair_type"] == "out-of-plane" and r["pair"] == it)])
        a = np.abs(e)
        q = np.percentile(e, [5, 25, 50, 75, 95])
        rows.append([meth, it, len(e), f"{a.mean():.3f}", f"{a.std():.3f}", f"{e.mean():.3f}"] + [f"{v:.3f}" for v in q])
out = ROOT / "In2Se3_runs" / "results" / "dist_abs_and_quantiles.csv"
with open(out, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["method", "item", "n", "mean_abs_pm", "std_abs_pm", "bias_pm", "p5", "p25", "p50", "p75", "p95"])
    w.writerows(rows)
for r in rows:
    print(" | ".join(map(str, r)))
