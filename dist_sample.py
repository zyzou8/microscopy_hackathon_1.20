"""Random sample of signed pair distance errors per method and distance type, for the dot overlay on the box chart.
Fixed seed; same pairs and methods as dist_stats.py."""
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
N = 400
rng = np.random.default_rng(0)
rows = []
for meth, files in srcs.items():
    D = []
    for f in files:
        D += [r for r in csv.DictReader(open(f)) if r["status"] == "ok"]
    for it in items:
        e = np.array([float(r["err_pm"]) for r in D if r["pair_type"] == it or
                      (r["pair_type"] == "out-of-plane" and r["pair"] == it)])
        s = rng.choice(e, size=min(N, len(e)), replace=False)
        rows += [[meth, it, f"{v:.3f}"] for v in s]
        print(meth, it, len(e), "sample min/max %.1f %.1f" % (s.min(), s.max()), "full min/max %.1f %.1f" % (e.min(), e.max()))
out = ROOT / "In2Se3_runs" / "results" / "dist_sample.csv"
with open(out, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["method", "item", "err_pm"])
    w.writerows(rows)
