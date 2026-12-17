"""Box chart of signed distance errors per method and distance type, from dist_abs_and_quantiles.csv
(written on Roar by dist_stats.py), with a random sample of 400 individual pair errors per box (dist_sample.py) as dots.
Box = 25-75%, line = median, whiskers = 5-95% of ALL pair errors; dots beyond the y-range are counted at the edge."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

TXT, TXT2, GRID, SURF = "#191919", "#666666", "#e6e6e6", "#ffffff"
C = {"U-Net": "#257de0", "Atomap, started at true positions": "#f47230", "Atomap, own peak finding": "#00b894"}
ORDER = list(C)
LABEL = {"U-Net": "U-Net", "Atomap, started at true positions": "Atomap (ground-truth initialized)",
         "Atomap, own peak finding": "Atomap (standard workflow)"}
ITEMS = [("in-plane", "In-plane"), ("L1-L2", "L1–L2\n(outer Se–In)"), ("L2-L3", "L2–L3\n(In–central Se)"),
         ("L3-L4", "L3–L4\n(central Se–In)"), ("L4-L5", "L4–L5\n(In–outer Se)"), ("vdW", "vdW gap")]
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 13, "axes.edgecolor": TXT2, "axes.labelcolor": TXT,
                     "xtick.color": TXT2, "ytick.color": TXT2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "axes.axisbelow": True, "savefig.dpi": 200,
                     "legend.frameon": False})

src = Path(__file__).resolve().parent / "figdata" / "dist_abs_and_quantiles.csv"
Q = {(r["method"], r["item"]): r for r in csv.DictReader(open(src))}
SMP = {}
for r in csv.DictReader(open(src.parent / "dist_sample.csv")):
    SMP.setdefault((r["method"], r["item"]), []).append(float(r["err_pm"]))
YLO, YHI = -40, 45                           # sampled dots outside this range are not drawn (counted in the footnote)
N_OUT = 0
rng = np.random.default_rng(1)

fig, ax = plt.subplots(figsize=(10, 6.8))
STEP = 1.25                                   # space between distance groups
w, off = 0.26, {m: d for m, d in zip(ORDER, (-0.32, 0.0, 0.32))}
for m in ORDER:
    stats = []
    for i, (it, _) in enumerate(ITEMS):
        r = Q[(m, it)]
        stats.append(dict(med=float(r["bias_pm"]),   # line drawn at the MEAN signed error, not the median
                           q1=float(r["p25"]), q3=float(r["p75"]), whislo=float(r["p5"]),
                          whishi=float(r["p95"]), fliers=[], label=""))
        x0 = i * STEP + off[m]
        e = np.array(SMP[(m, it)])
        inside = e[(e >= YLO) & (e <= YHI)]
        jit = rng.uniform(-w * 0.42, w * 0.42, len(inside))
        ax.scatter(x0 + jit, inside, s=5, color=C[m], alpha=0.35, linewidths=0, zorder=2)
        N_OUT += len(e) - len(inside)
    pos = np.arange(len(ITEMS)) * STEP + off[m]
    ax.bxp(stats, positions=pos, widths=w, showfliers=False, patch_artist=True, manage_ticks=False,
           boxprops=dict(facecolor="none", edgecolor=C[m], linewidth=2),
           medianprops=dict(color=TXT, linewidth=2), whiskerprops=dict(color=C[m], linewidth=2),
           capprops=dict(color=C[m], linewidth=2), zorder=3)
    ax.plot([], [], "s", color=C[m], ms=10, label=LABEL[m])
ax.axhline(0, color=TXT2, lw=1, zorder=0)
ax.set_xticks(np.arange(len(ITEMS)) * STEP, [l for _, l in ITEMS])
ax.set_xlim(-0.6, (len(ITEMS) - 1) * STEP + 0.6)
ax.set_ylim(YLO, YHI)
ax.set_yticks(range(-40, 41, 10))
ax.tick_params(axis="x", length=0, labelsize=12)
ax.grid(axis="x", visible=False)
ax.set_ylabel("Distance error, measured − true (pm)")
ax.legend(loc="lower left", bbox_to_anchor=(0, 1.01), ncol=3, fontsize=12, handletextpad=0.4, columnspacing=1.6)
N_ALL = sum(len(v) for v in SMP.values())
fig.text(0.01, 0.01, "All 1000 images (U-Net: 5-fold cross-validation). Box = 25th–75th percentile, black line = mean, whiskers = 5th–95th\n"
         f"percentile of all pairs. Dots = 400 randomly sampled pairs per box; {N_OUT} of {N_ALL} dots beyond the axis range are not shown.",
         fontsize=10.5, color=TXT2)
print("dots not shown:", N_OUT, "of", N_ALL)
fig.tight_layout(rect=(0, 0.06, 1, 1))
fig.savefig(Path(__file__).resolve().parent / "out" / "fig2_distance_errors_box.png")
print("saved")
