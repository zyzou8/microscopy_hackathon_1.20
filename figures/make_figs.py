"""Figures for the 1.20 summary and video. Inputs: figdata/ (copied from Roar). Outputs: out/*.png (static, light)."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tifffile

D = Path("figdata")
OUT = Path("out"); OUT.mkdir(exist_ok=True)
PX_A = 0.099172

TXT, TXT2, GRID, SURF = "#191919", "#666666", "#e6e6e6", "#ffffff"
C = {"U-Net (5-fold CV)": "#257de0", "atomap (from true positions)": "#f47230", "atomap": "#00b894"}
LAB = {"U-Net (5-fold CV)": "U-Net", "atomap (from true positions)": "Atomap (ground-truth initialized)",
       "atomap": "Atomap (standard workflow)"}
ORDER = ["U-Net (5-fold CV)", "atomap (from true positions)", "atomap"]
MK = {"U-Net (5-fold CV)": "o", "atomap (from true positions)": "s", "atomap": "D"}

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "axes.edgecolor": TXT2, "axes.labelcolor": TXT,
                     "xtick.color": TXT2, "ytick.color": TXT2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
                     "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.dpi": 200, "legend.frameon": False})

R = list(csv.DictReader(open(D / "methods_signed.csv")))
DET = list(csv.DictReader(open(D / "methods_detection.csv")))


def g(m, lev, kind, item):
    for r in R:
        if (r["method"], r["level"], r["kind"], r["item"]) == (m, lev, kind, item):
            return {k: (float(v) if k not in ("method", "level", "kind", "item") else v) for k, v in r.items()}
    raise KeyError((m, lev, kind, item))


def legend_top(ax, ncol=3):
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.02), ncol=ncol, fontsize=10, handletextpad=0.4, columnspacing=1.4)


# ------------------------------------------------------------------ Fig 2: distance errors (bias +- std)
def fig_distances():
    items = [("in-plane", "In-plane"), ("L1-L2", "L1–L2\n(outer Se–In)"), ("L2-L3", "L2–L3\n(In–central Se)"),
             ("L3-L4", "L3–L4\n(central Se–In)"), ("L4-L5", "L4–L5\n(In–outer Se)"), ("vdW", "vdW gap\n(L5–L1)")]
    fig, ax = plt.subplots(figsize=(10, 4.6))
    x = np.arange(len(items))
    off = {"U-Net (5-fold CV)": -0.22, "atomap (from true positions)": 0.0, "atomap": 0.22}
    for m in ORDER:
        b = np.array([g(m, "all", "dist", it)["bias_pm"] for it, _ in items])
        s = np.array([g(m, "all", "dist", it)["std_pm"] for it, _ in items])
        ax.errorbar(x + off[m], b, yerr=s, fmt=MK[m], ms=8, color=C[m], ecolor=C[m], elinewidth=2, capsize=0,
                    mec=SURF, mew=1.5, label=LAB[m] + " (bias ± std)")
    ax.axhline(0, color=TXT2, lw=1)
    ax.set_xticks(x, [l for _, l in items])
    ax.set_ylabel("Distance error, measured − true (pm)")
    ax.set_ylim(-21, 23)
    for i, it in enumerate(items):
        bb = g("atomap (from true positions)", "all", "dist", it[0])["bias_pm"]
        sd = g("atomap (from true positions)", "all", "dist", it[0])["std_pm"]
        if abs(bb) > 3:
            yy = bb + sd + 1.2 if bb > 0 else bb - sd - 1.2
            ax.text(i + off['atomap (from true positions)'], yy, f"{bb:+.1f} pm", fontsize=10, color=TXT, ha="center",
                    va="bottom" if bb > 0 else "top")
    legend_top(ax, 1)
    fig.text(0.01, 0.01, "All 1000 images; U-Net from 5-fold cross-validation. Whiskers = ±1 std of individual pair errors.",
             fontsize=9, color=TXT2)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(OUT / "fig2_distance_errors.png")
    plt.close(fig)


# ------------------------------------------------------------------ Fig 3: outer-Se pull vs dose and thickness
def fig_pull():
    dose = [("clean", "noise-free"), ("N1000", "≈1000"), ("N316", "≈316"), ("N100", "≈100")]
    thick = [(f"T{t}", f"{t}") for t in (10, 20, 30, 40, 50)]
    fig, axs = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True, gridspec_kw={"width_ratios": [4, 5]})
    for ax, levs, xl in ((axs[0], dose, "Dose (electrons per pixel)"), (axs[1], thick, "Specimen thickness (nm)")):
        x = np.arange(len(levs))
        for m in ORDER:
            v = [g(m, l, "outerSe_toward_centre", "Lboth") for l, _ in levs]
            b = np.array([q["bias_pm"] for q in v])
            lo = b - np.array([q["ci95_lo_pm"] for q in v]); hi = np.array([q["ci95_hi_pm"] for q in v]) - b
            ax.plot(x, b, color=C[m], lw=2, zorder=2)
            ax.errorbar(x, b, yerr=[lo, hi], fmt=MK[m], ms=8, color=C[m], elinewidth=2, capsize=0, mec=SURF, mew=1.5,
                        label=LAB[m], zorder=3)
        ax.axhline(0, color=TXT2, lw=1)
        ax.set_xticks(x, [l for _, l in levs])
        ax.set_xlabel(xl)
    axs[0].set_ylabel("Outer-Se shift toward In (pm)\nmean with 95% CI")
    axs[0].set_ylim(-1, 8)
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper left", bbox_to_anchor=(0.06, 1.0), ncol=3, fontsize=10)
    fig.text(0.01, 0.01, "Positive = outer Se (L1, L5) displaced along c toward its In neighbor / the QL center. "
             "95% CI from bootstrap over images.", fontsize=9, color=TXT2)
    fig.tight_layout(rect=(0, 0.04, 1, 0.92))
    fig.savefig(OUT / "fig3_outerSe_pull.png")
    plt.close(fig)


# ------------------------------------------------------------------ Fig 4: precision vs dose with the single-column bound
def fig_precision():
    dose = [("clean", "noise-free"), ("N1000", "≈1000"), ("N316", "≈316"), ("N100", "≈100")]
    crlb = [3, 11, 18, 28]                 # README_baseline.md leakage audit, rough (+-2x)
    fig, ax = plt.subplots(figsize=(10, 4.6))
    x = np.arange(len(dose))
    ax.fill_between(x, np.array(crlb) / 2, np.array(crlb) * 2, color="#d9d9d9", alpha=0.6, lw=0,
                    label="Single-column precision limit\n(Cramér–Rao estimate, ±2×)")
    ax.plot(x, crlb, color=TXT2, lw=1.5, ls="--")
    for m in ORDER:
        s = [g(m, l, "loc_n", "all/Lall")["std_pm"] for l, _ in dose]
        ax.plot(x, s, color=C[m], lw=2)
        ax.plot(x, s, MK[m], ms=8, color=C[m], mec=SURF, mew=1.5, label=LAB[m])
    ax.set_yscale("log")
    ax.set_yticks([0.5, 1, 2, 5, 10, 20, 50], ["0.5", "1", "2", "5", "10", "20", "50"])
    ax.set_xticks(x, [l for _, l in dose])
    ax.set_xlabel("Dose (electrons per pixel)")
    ax.set_ylabel("Std of position error along c (pm)")
    ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), fontsize=10)
    fig.text(0.01, 0.01, "All columns, all thicknesses. Ground-truth-initialized Atomap is anchored at the true positions by its start,\n"
             "so its spread is optimistic at low dose; its bias (Fig. 3) is not affected. Limit estimated from image noise and column contrast.", fontsize=9, color=TXT2)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(OUT / "fig4_precision_vs_limit.png")
    plt.close(fig)


# ------------------------------------------------------------------ Fig 1: image, layers and magnified error vectors
def read_cols(name):
    rows = list(csv.DictReader(open(D / f"img136_{name}.csv")))
    return [r for r in rows if r["status"] == "TP"]


def fig_overview():
    img = tifffile.imread(D / "img_0136.tif").astype(float)
    lab = list(csv.DictReader(open(D / "img136_labels.csv")))
    cols = list(csv.DictReader(open(D / "img136_unet.csv")))
    y0, y1, x0, x1 = 40, 216, 40, 216
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.9), gridspec_kw={"width_ratios": [1, 1.15]})
    ax = axs[0]
    ax.imshow(img[y0:y1, x0:x1], cmap="gray", extent=(x0 - 0.5, x1 - 0.5, y1 - 0.5, y0 - 0.5))
    site_style = {"In": ("o", "#ffffff"), "Se_outer": ("^", "#ffd166"), "Se_center": ("s", "#ffd166")}
    for r in lab:
        x, y = float(r["x_px"]), float(r["y_px"])
        if x0 <= x < x1 and y0 <= y < y1:
            mk, fc = site_style[r["site"]]
            ax.plot(x, y, mk, ms=4, mfc="none", mec=fc, mew=0.9)
    # layer labels for the QL that is fully inside the crop: rightmost column of each layer
    inside = [c for c in cols if x0 <= float(c["x_px"]) < x1 and y0 <= float(c["y_px"]) < y1 and c["ql"] != ""]
    qls = sorted({c["ql"] for c in inside})
    full = [q for q in qls if {c["layer"] for c in inside if c["ql"] == q} == set("12345")]
    q = full[0]
    for L in "12345":
        cc = max((c for c in inside if c["ql"] == q and c["layer"] == L), key=lambda c: float(c["x_px"]))
        ax.text(x1 + 1, float(cc["y_px"]), f"L{L}", color=TXT, fontsize=9.5, va="center", ha="left", clip_on=False)
    ax.set_title("β-In₂Se₃ [100], simulated HAADF-STEM\n(noise-free, 30 nm; ○ In, △ outer Se, □ central Se)", fontsize=10.5, color=TXT)
    ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    bar_px = 5 / PX_A
    ax.plot([x1 - 8 - bar_px, x1 - 8], [y1 - 8, y1 - 8], color="white", lw=3)
    ax.text(x1 - 8 - bar_px / 2, y1 - 12, "5 Å", color="white", ha="center", va="bottom", fontsize=9)

    # (b) mean shift along c per layer, drawn on the true layer heights (A); arrows magnified
    ax = axs[1]
    z = {"L1": 0.0, "L2": 1.348, "L3": 3.192, "L4": 5.036, "L5": 6.384, "L1'": 9.068}
    site = {"L1": "Se_outer", "L2": "In", "L3": "Se_center", "L4": "In", "L5": "Se_outer", "L1'": "Se_outer"}
    mag = 20
    xa, xu = 0.0, 1.0
    for L, zz in z.items():
        key = "L1" if L == "L1'" else L
        mk = {"In": "o", "Se_outer": "^", "Se_center": "s"}[site[L]]
        for xx in (xa, xu):
            ax.plot(xx, zz, mk, ms=11, mfc="#f2f2f2", mec=TXT2, mew=1.2, zorder=2)
        ax.text(-0.75, zz, L.replace("'", " (next QL)"), va="center", ha="left", fontsize=10, color=TXT)
        for xx, m in ((xa, "atomap (from true positions)"), (xu, "U-Net (5-fold CV)")):
            b = g(m, "all", "loc_n", f"{site[L]}/L{key[1]}")["bias_pm"]
            if abs(b) * mag / 100 > 0.12:
                ax.annotate("", xy=(xx, zz + b * mag / 100), xytext=(xx, zz),
                            arrowprops=dict(arrowstyle="-|>", color=C[m], lw=2.2, mutation_scale=12), zorder=3)
            ax.text(xx + 0.13, zz + (0.25 if b >= 0 else -0.25) * (abs(b) * mag / 100 > 0.12), f"{b:+.2f} pm",
                    va="center", ha="left", fontsize=9.5, color=TXT)
    ax.axhspan(z["L5"], z["L1'"], color="#f4f4f4", zorder=0)
    ax.text(0.5, (z["L5"] + z["L1'"]) / 2, "vdW gap", ha="center", va="center", fontsize=9.5, color=TXT2)
    ax.set_xlim(-0.8, 1.75); ax.set_ylim(10.2, -1.2)
    ax.set_xticks([xa, xu], ["Atomap\n(ground-truth initialized)", "U-Net"])
    for t, m in zip(ax.get_xticklabels(), ("atomap (from true positions)", "U-Net (5-fold CV)")):
        t.set_color(C[m])
    ax.set_yticks([0, 2, 4, 6, 8]); ax.set_ylabel("Position along c (Å)")
    ax.grid(False); ax.spines["bottom"].set_visible(False); ax.tick_params(axis="x", length=0)
    ax.set_title(f"Mean shift of each layer along c, all 1000 images\n(arrows magnified ×{mag})", fontsize=10.5, color=TXT)
    fig.tight_layout()
    fig.savefig(OUT / "fig1_overview_layers.png")
    plt.close(fig)


if __name__ == "__main__":
    fig_overview(); fig_distances(); fig_pull(); fig_precision()
    print("done")
