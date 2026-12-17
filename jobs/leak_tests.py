import sys, json, hashlib
from types import SimpleNamespace
import numpy as np, torch
sys.path.insert(0, "/scratch/ypz5502/hackathon_1.20")
import In2Se3_unet as M
R = "/scratch/ypz5502/hackathon_1.20/"
D = R + "datasets_In2Se3/N1000_clean10_low0_high90"
MD = R + "In2Se3_runs/models/N1000_clean10_low0_high90/"
images, meta, pts = M.load_dataset(D)
px = M.pixel_A_of(D)
N = len(images)
print("== 1. split integrity (every split.json of every model)")
import glob
for f in sorted(glob.glob(R + "In2Se3_runs/models/*/seed*/split.json")):
    s = json.load(open(f)); tr, va, te = set(s["train"]), set(s["val"]), set(s["test"])
    print(f"  {f.split('models/')[1]}: train {len(tr)} val {len(va)} test {len(te)}; overlaps tr&te {len(tr&te)}, va&te {len(va&te)}, tr&va {len(tr&va)}; union {len(tr|va|te)}")
args = SimpleNamespace(tol_A=0.5, margin_A=0.8, thr=0.2, min_dist_A=1.4, nms_A=1.0)
dev = torch.device("cpu")
model, cfg = M.load_model(MD + "seed1/model.pt", dev)
sp = json.load(open(MD + "seed1/split.json"))
rng = np.random.default_rng(0)

def run(ids, imgs):
    hm = M.predict(model, imgs, dev)
    pr = M.peaks_from_heatmap(hm, args.thr, args.min_dist_A / px, args.nms_A / px)
    out = []
    for k, i in enumerate(ids):
        out.append(M.analyze_image(pr[k], pts[i], px, args, 256))
    return out

def stats(res, sel=lambda r: True):
    tp = [r for a in res for r in a["cols"] if r["status"] == "TP" and sel(r)]
    fn = [r for a in res for r in a["cols"] if r["status"] == "FN" and sel(r)]
    e = np.array([[r["eu"], r["en"]] for r in tp if np.isfinite(r["eu"])])
    fp = sum(1 for a in res for r in a["cols"] if r["status"] == "FP")
    return dict(n=len(tp) + len(fn), det=len(tp) / max(len(tp) + len(fn), 1), fp=fp,
                std_u=e[:, 0].std() if len(e) else np.nan, std_n=e[:, 1].std() if len(e) else np.nan,
                rms=float(np.sqrt((e ** 2).sum(1).mean())) if len(e) else np.nan)

print("\n== 2. train vs val vs test error (same model, seed 1 of the 9:1 baseline; 100 random images each)")
sets = {}
for nm in ("train", "val", "test"):
    ids = np.array(sp[nm]); ids = ids[rng.permutation(len(ids))][:100]
    sets[nm] = (ids, run(ids, images[ids]))
    s = stats(sets[nm][1])
    print(f"  {nm:<6} n_cols {s['n']:6d} detection {s['det']:.4f} false {s['fp']:3d}  std u {s['std_u']:.3f}  std n {s['std_n']:.3f}  rms2d {s['rms']:.3f} pm")

print("\n== 3. are the test errors common-mode across an image (lattice prior) or independent per column?")
ids, res = sets["test"]
fr_t, fr_a, rho_n, rho_all = [], [], [], []
for a in res:
    tp = [r for r in a["cols"] if r["status"] == "TP"]
    if len(tp) < 20: continue
    X = np.array([[r["x"], r["y"]] for r in tp]); E = np.array([[r["ex"], r["ey"]] for r in tp])
    tot = (E ** 2).sum()
    Et = E - E.mean(0)
    A = np.c_[X, np.ones(len(X))]
    coef, *_ = np.linalg.lstsq(A, E, rcond=None)
    Ea = E - A @ coef
    fr_t.append(1 - (Et ** 2).sum() / tot); fr_a.append(1 - (Ea ** 2).sum() / tot)
    d = np.hypot(X[:, None, 0] - X[None, :, 0], X[:, None, 1] - X[None, :, 1]) * px
    iu = np.triu_indices(len(X), 1); m = (d[iu] < 4.0)
    i, j = iu[0][m], iu[1][m]
    rho_n.append(((E[i] * E[j]).sum(1)).sum() / (0.5 * ((E[i] ** 2).sum(1) + (E[j] ** 2).sum(1))).sum())
print(f"  share of squared error explained by one translation per image: median {np.median(fr_t):.3f}")
print(f"  share explained by one affine (6 params) per image          : median {np.median(fr_a):.3f}")
print(f"  correlation of the error vectors of neighbouring columns     : mean {np.mean(rho_n):+.3f}  (0 = independent)")

print("\n== 4. masking test: replace the left half (x < 128) by pixel-shuffled noise of the same image; does the network still find / place columns there?")
ids = np.array(sp["test"])[:100]
ims = images[ids].copy()
for k in range(len(ims)):
    left = ims[k][:, :128].ravel().copy(); rng.shuffle(left); ims[k][:, :128] = left.reshape(256, 128)
res = run(ids, ims)
bands = [("masked, 0-40 px from the visible half", lambda r: 88 <= r["x"] < 128), ("masked, 40-90 px away", lambda r: 38 <= r["x"] < 88),
         ("masked, >90 px away (x<38)", lambda r: r["x"] < 38), ("visible half, >20 px from the edge", lambda r: r["x"] >= 148)]
for nm, f in bands:
    s = stats(res, f)
    print(f"  {nm:<40} n {s['n']:5d} detection {s['det']:.3f}  std u {s['std_u']:.2f}  std n {s['std_n']:.2f} pm")
fpm = sum(1 for a in res for r in a["cols"] if r["status"] == "FP" and r["x"] < 128)
fpv = sum(1 for a in res for r in a["cols"] if r["status"] == "FP" and r["x"] >= 128)
print(f"  false detections in the masked half: {fpm}, in the visible half: {fpv}")
print("\n== 5. same masking test with the whole image replaced by shuffled noise: where does the net put columns?")
ims = images[ids[:30]].copy()
for k in range(len(ims)):
    p = ims[k].ravel().copy(); rng.shuffle(p); ims[k] = p.reshape(256, 256)
res = run(ids[:30], ims)
print(f"  pure-noise inputs: predicted columns per image {np.mean([sum(1 for r in a['cols'] if r['status']=='FP') for a in res]):.1f} (real images have ~103), detected GT columns {stats(res)['det']:.3f}")
