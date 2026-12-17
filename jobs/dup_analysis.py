import sys, json, hashlib
import numpy as np, pandas as pd
sys.path.insert(0, "/scratch/ypz5502/hackathon_1.20")
import In2Se3_unet as M
D = "/scratch/ypz5502/hackathon_1.20/datasets_In2Se3/N1000_clean10_low0_high90"
OUT = "/scratch/ypz5502/hackathon_1.20/dup_analysis/"
images, meta, pts = M.load_dataset(D)
m = pd.read_csv(D + "/meta.csv")
N = len(m)
print("== 1. exact duplicates")
h = [hashlib.md5(images[i].tobytes()).hexdigest() for i in range(N)]
print("identical image files:", N - len(set(h)))
print("identical label sets:", N - len({tuple(sorted((round(x, 3), round(y, 3)) for x, y, _, _ in p)) for p in pts}))
print("\n== 2. generation parameters")
for c in ["thickness_nm", "rotation_deg", "x0_A", "y0_A", "blur_sigma_A", "scale_diff", "shear", "jitter_sigma_px", "dose_e_per_A2", "read_frac", "row_frac"]:
    v = m[c].dropna()
    print(f"  {c:<16} unique {v.nunique():4d}/{len(v)}  min {v.min():.4g} max {v.max():.4g}")
print("  same (thickness, rotation) pairs:", int(m.duplicated(["thickness_nm", "rotation_deg"]).sum()),
      "| same (thickness, x0, y0):", int(m.duplicated(["thickness_nm", "x0_A", "y0_A"]).sum()))
print("\n== 3. geometry similarity from labels (noise-free): same view <=> same label layout")
# raster of all label positions at 1/4 resolution, gaussian sigma 1 grid px
g = 64
yy, xx = np.mgrid[0:g, 0:g]
V = np.zeros((N, g * g), np.float32)
for i, p in enumerate(pts):
    hm = np.zeros((g, g), np.float32)
    for x, y, s, _ in p:
        hm += np.exp(-(((xx + 0.5) * 4 - 0.5 - x) ** 2 + ((yy + 0.5) * 4 - 0.5 - y) ** 2) / (2 * 4.0 ** 2))
    V[i] = (hm - hm.mean()).ravel()
V /= np.linalg.norm(V, axis=1, keepdims=True)
S = V @ V.T
np.fill_diagonal(S, -1)
th = m.thickness_nominal_nm.values
same_th = th[:, None] == th[None, :]
nn_same = np.where(same_th, S, -1).max(1)
nn_other = np.where(~same_th, S, -1).max(1)
q = [50, 90, 99, 100]
print("  nearest-neighbour label-layout cosine, same thickness :", dict(zip(q, np.round(np.percentile(nn_same, q), 3))))
print("  nearest-neighbour label-layout cosine, other thickness:", dict(zip(q, np.round(np.percentile(nn_other, q), 3))))
iu = np.triu_indices(N, 1)
pairs = sorted(zip(S[iu], iu[0], iu[1]), reverse=True)[:15]
print("  top pairs (cosine, i, j, thickness i/j, rot i/j, group i/j):")
for s, i, j in pairs:
    print(f"   {s:.3f} {i:4d} {j:4d}  {m.thickness_nm[i]:.1f}/{m.thickness_nm[j]:.1f}  {m.rotation_deg[i]:+.1f}/{m.rotation_deg[j]:+.1f}  {m.group[i]}/{m.group[j]}")
print("\n== 4. exact view match test: do the top pairs share columns at the same pixel positions?")
def frac_same(i, j, tol=0.5):
    A = np.array([(x, y) for x, y, _, _ in pts[i]]); B = np.array([(x, y) for x, y, _, _ in pts[j]])
    d = np.hypot(A[:, None, 0] - B[None, :, 0], A[:, None, 1] - B[None, :, 1]).min(1)
    return float((d < tol).mean())
for s, i, j in pairs[:8]:
    print(f"   {i}-{j}: {frac_same(i, j):.2f} of columns of i within 0.5 px of a column of j (cosine {s:.3f})")
rng = np.random.default_rng(0)
rp = [(rng.integers(N), rng.integers(N)) for _ in range(300)]
fr = [frac_same(i, j) for i, j in rp if i != j and th[i] == th[j]]
print(f"   reference: random same-thickness pairs: mean {np.mean(fr):.2f}, max {np.max(fr):.2f}")
print("\n== 5. nearest label-layout sim of each image to others, and clean vs high")
cl = (m.group == "clean").values
print("  clean image -> most similar HIGH image: cosine quantiles", np.round(np.percentile([np.where(~cl & same_th[i], S[i], -1).max() for i in np.nonzero(cl)[0]], [50, 90, 100]), 3))
print("\n== 6. train/test leakage (split of the baseline)")
sp = json.load(open(OUT.rsplit("/dup", 1)[0] + "/In2Se3_runs/models/N1000_clean10_low0_high90/seed1/split.json"))
tr, va, te = np.array(sp["train"]), np.array(sp["val"]), np.array(sp["test"])
def best(a, b):
    return np.array([np.where(same_th[i, b], S[i, b], -1).max() for i in a])
for nm, a in (("test", te), ("val", va)):
    print(f"  {nm} -> nearest train, same thickness: cosine median {np.median(best(a, tr)):.3f} max {best(a, tr).max():.3f}")
print(f"  train -> nearest other train: median {np.median(best(tr[:200], tr)):.3f}")
print("\n== 7. pixel-level: are images noisy copies of each other? correlation of images with the highest label similarity")
def small(i):
    a = images[i].reshape(64, 4, 64, 4).mean((1, 3)); a = a - a.mean(); return a.ravel() / np.linalg.norm(a)
for s, i, j in pairs[:5]:
    print(f"   {i}-{j}: label cosine {s:.3f}, image-pixel correlation {float(small(i) @ small(j)):+.3f}")
rc = [float(small(i) @ small(j)) for i, j in rp[:200] if i != j]
print(f"   reference random pairs: |corr| mean {np.mean(np.abs(rc)):.3f}")
pd.DataFrame({"image_id": np.arange(N), "nn_same_thickness": nn_same, "nn_other_thickness": nn_other}).to_csv(OUT + "nn_similarity.csv", index=False)
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].hist(nn_same, 40, alpha=.7, label="same thickness"); ax[0].hist(nn_other, 40, alpha=.7, label="other thickness")
ax[0].set_xlabel("nearest-neighbour label-layout cosine"); ax[0].legend()
ax[1].scatter(m.rotation_deg, nn_same, s=4, c=cl, cmap="coolwarm"); ax[1].set_xlabel("rotation_deg"); ax[1].set_ylabel("nn cosine (same thickness)")
fig.tight_layout(); fig.savefig(OUT + "similarity.png", dpi=120)
