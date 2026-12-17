"""Overlay + distance-map figure for every image, from the 5-fold out-of-fold evaluation CSVs (no inference)."""
import sys, csv, glob, json
from multiprocessing import Pool
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, "/scratch/ypz5502/hackathon_1.20")
import In2Se3_unet as M
ROOT = Path("/scratch/ypz5502/hackathon_1.20")
D = ROOT / "datasets_In2Se3/N1000_clean10_low0_high90"
OUT = ROOT / "human_eval"
VMAX = 5.0                                    # |error| colour scale 0..VMAX (pm) in every figure, so images are comparable
COL = {"In": "#D55E00", "Se_outer": "#0072B2", "Se_center": "#009E73"}

images, meta, pts = M.load_dataset(D)
px = M.pixel_A_of(D)
cols, dists, fold_of = [], [], {}
for k in range(5):
    md = ROOT / f"In2Se3_runs/models/{D.name}__fold{k}of5/seed1"
    c, d = pd.read_csv(md / "eval_columns.csv"), pd.read_csv(md / "eval_distances.csv")
    for i in json.load(open(md / "split.json"))["test"]:
        assert i not in fold_of
        fold_of[i] = k
    cols.append(c); dists.append(d)
assert len(fold_of) == len(images), "every image must be in exactly one test fold"
cols = dict(tuple(pd.concat(cols).groupby("image_id")))
dists = dict(tuple(pd.concat(dists).groupby("image_id")))


def ms(v):
    v = np.abs(np.asarray(v, float)); v = v[np.isfinite(v)]
    return (np.nan, np.nan, 0) if len(v) == 0 else (v.mean(), v.std(), len(v))


def render(i):
    m, c, d = meta[i], cols[i], dists[i]
    lv = M.level_of(m)
    tp = c[c.status == "TP"]
    nfn, nfp = int((c.status == "FN").sum()), int((c.status == "FP").sum())
    ok = d[d.status == "ok"]
    G = np.array([(p[0], p[1]) for p in pts[i]])
    P = np.full_like(G, np.nan)
    for r in tp.itertuples():                  # predicted position = GT + error
        j = int(np.argmin((G[:, 0] - r.x_px) ** 2 + (G[:, 1] - r.y_px) ** 2))
        P[j] = G[j] + np.array([r.err_x_pm, r.err_y_pm]) / (px * 100)

    fig = plt.figure(figsize=(17, 10))
    gs = fig.add_gridspec(2, 2, height_ratios=[7.5, 2.3], hspace=0.05, wspace=0.08, left=0.02, right=0.95, top=0.92, bottom=0.01)
    ax0, ax1, axt = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, :])
    for ax in (ax0, ax1):
        ax.imshow(images[i], cmap="gray", vmin=0, vmax=1); ax.set_xticks([]); ax.set_yticks([])
    for s in M.SITES:
        q = np.array([(p[0], p[1]) for p in pts[i] if p[2] == s])
        ax0.scatter(q[:, 0], q[:, 1], s=60, facecolors="none", edgecolors=COL[s], linewidths=1.2, label=f"{s} (GT circle, prediction x)")
    for s in M.SITES:
        sel = tp[tp.pred_site == s]
        idx = [int(np.argmin((G[:, 0] - r.x_px) ** 2 + (G[:, 1] - r.y_px) ** 2)) for r in sel.itertuples()]
        if idx:
            ax0.scatter(P[idx, 0], P[idx, 1], s=28, marker="x", color=COL[s], linewidths=1.2)
    ax0.legend(loc="upper right", fontsize=7, framealpha=0.8)
    cmap = plt.get_cmap("viridis")
    for r in d.itertuples():
        if r.pair_type == "in-plane" or r.status == "edge":
            continue
        a, b = (P[r.col_i], P[r.col_j]) if r.status == "ok" else (G[r.col_i], G[r.col_j])
        kw = dict(color=cmap(np.clip(abs(r.err_pm) / VMAX, 0, 1)), lw=2.2) if r.status == "ok" else dict(color="0.5", lw=1.2, ls="--")
        ax1.plot([a[0], b[0]], [a[1], b[1]], **kw)
    ax1.set_title(f"out-of-plane + vdW pairs: |distance error| (colour, fixed 0-{VMAX:g} pm; grey dashed = lost)", fontsize=10)
    fig.colorbar(plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(0, VMAX)), ax=ax1, fraction=0.046, pad=0.02,
                 label="|predicted - GT| (pm)")
    ne = "-" if m["N_e"] == "" else f"{float(m['N_e']):.0f}"
    fig.suptitle(f"image {i:04d}  |  {m['group']} ({lv})  |  {float(m['thickness_nm']):.1f} nm  |  N_e {ne} e/px  |  rotation {float(m['rotation_deg']):.1f} deg  "
                 f"|  predicted by CV fold {fold_of[i]} (image not used in its training)", fontsize=13)

    bu, su, _ = ms(tp.err_u_pm); bn, sn, _ = ms(tp.err_n_pm)
    outer = tp[tp.err_n_toward_centre_pm.notna()].err_n_toward_centre_pm
    bo, so, no = ms(outer)
    rms2 = float(np.sqrt(np.mean(tp.err_x_pm ** 2 + tp.err_y_pm ** 2)))
    left = [f"MEAN ABSOLUTE ERROR (std in brackets), pm",
            f"detected {len(tp)}/{len(tp) + nfn}    false detections {nfp}    class errors {int((tp.site != tp.pred_site).sum())}",
            f"localization, in-plane u : {bu:.2f}  (std {su:.2f})",
            f"localization, c-axis n   : {bn:.2f}  (std {sn:.2f})",
            f"2D RMS {rms2:.2f}",
            f"outer Se |n error|       : {bo:.2f}  (std {so:.2f}, n={no})",
            "(circles without x: within 0.8 A of the edge, not scored)"]
    mid = ["mean |error| by layer        u        n"]
    for lay in M.LAYERS:
        t = tp[tp.layer == lay]
        mid.append(f"                      L{lay}  {t.err_u_pm.abs().mean():6.2f}   {t.err_n_pm.abs().mean():6.2f}")
    right = ["distance |predicted - GT|"]
    stats = {}
    for name, sel in [("in-plane", ok.pair_type == "in-plane"), ("out-of-plane", ok.pair_type == "out-of-plane"), ("vdW", ok.pair_type == "vdW")] + \
                     [(t, (ok.pair == t) & (ok.pair_type == "out-of-plane")) for t in M.OOP_TYPES]:
        b, s, n = ms(ok[sel].err_pm)
        stats[name] = b
        right.append(f"{name:<13}: {b:6.2f}  (std {s:.2f}, n={n})")
    for x, txt in ((0.005, left), (0.40, mid), (0.67, right)):
        axt.text(x, 0.98, "\n".join(txt), va="top", ha="left", family="monospace", fontsize=10.5, transform=axt.transAxes)
    axt.axis("off")
    name = f"{lv}/img_{i:04d}_{lv}_{int(m['thickness_nominal_nm'])}nm.png"
    fig.savefig(OUT / name, dpi=100)
    plt.close(fig)
    return dict(image_id=i, file=name, level=lv, thickness_nm=m["thickness_nm"], N_e=m["N_e"], cv_fold=fold_of[i], detected=len(tp),
                missed=nfn, false=nfp, meanabs_u_pm=round(bu, 3), std_u_pm=round(su, 3), meanabs_n_pm=round(bn, 3), std_n_pm=round(sn, 3),
                rms_2d_pm=round(rms2, 3), outerSe_meanabs_n_pm=round(bo, 3),
                **{f"dist_meanabs_{k}_pm": round(v, 3) for k, v in stats.items()},
                max_abs_dist_err_pm=round(float(ok.err_pm.abs().max()), 3))


if __name__ == "__main__":
    for lv in M.IN_RANGE:
        (OUT / lv).mkdir(parents=True, exist_ok=True)
    ids = [int(a) for a in sys.argv[1:]] or list(range(len(images)))
    with Pool(8) as p:
        rows = p.map(render, ids, chunksize=4)
    if len(ids) == len(images):
        pd.DataFrame(rows).sort_values("rms_2d_pm", ascending=False).to_csv(OUT / "index.csv", index=False)
    print(f"{len(rows)} figures written to {OUT}")
