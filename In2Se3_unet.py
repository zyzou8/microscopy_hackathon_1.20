"""In2Se3 [100] U-Net baseline. Adapted from STO_unet.py (SrTiO3); see CHANGES.md for every change."""
import argparse
import csv
import datetime
import json
import platform
import re
import sys
import time
from pathlib import Path

import numpy as np

PROJECT = Path(__file__).resolve().parent
DATA_UNET = PROJECT / "datasets_In2Se3"            # overridden by --data-root
OUT_ROOT = PROJECT / "In2Se3_runs"                 # overridden by --out-root
MODELS = OUT_ROOT / "models"
RESULTS = OUT_ROOT / "results"
EVAL_DEFAULT = None                                # None = the held-out test split stored with each model (split.json)
DATASET_DEFAULT = "N1000_clean10_low0_high90"
PIXEL_A_FALLBACK = None                            # pixel size is never hard-coded: always read from recipe.json
SITES = ("In", "Se_outer", "Se_center")            # channel order of heatmaps / network output
LAYERS = (1, 2, 3, 4, 5)
IN_RANGE = ["clean", "N100", "N316", "N1000"]      # detection / precision levels used by the pass gate
THICK = [f"T{t}" for t in (10, 20, 30, 40, 50)]
NE_LEVELS = (100.0, 316.0, 1000.0)                 # N_e levels; bin edges are the log midpoints
OOP_TYPES = ("L1-L2", "L2-L3", "L3-L4", "L4-L5")
KNOWN = {"L1-L2": 1.348, "L4-L5": 1.348, "L2-L3": 1.844, "L3-L4": 1.844, "vdW": 2.684, "in-plane": 3.45}  # Angstrom
MIN_DIST_A_DEFAULT = 1.4                           # within-channel peak separation, see CHANGES.md item 7
NMS_A = 1.0                                        # cross-channel NMS radius
TRAIN_VERSION = 1
EVAL_VERSION = 4


def set_roots(data_root, out_root):
    global DATA_UNET, OUT_ROOT, MODELS, RESULTS
    DATA_UNET = Path(data_root)
    OUT_ROOT = Path(out_root)
    MODELS = OUT_ROOT / "models"
    RESULTS = OUT_ROOT / "results"


def read_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def read_stack(path):
    from PIL import Image
    im = Image.open(path)
    out = np.empty((im.n_frames, im.height, im.width), np.float32)
    for k in range(im.n_frames):
        im.seek(k)
        out[k] = np.asarray(im, dtype=np.float32)
    return out


def read_frame(path):
    try:
        from PIL import Image
        a = np.asarray(Image.open(path), dtype=np.float32)
        if a.ndim == 2:
            return a
    except Exception:
        pass
    import tifffile
    return np.asarray(tifffile.imread(path), dtype=np.float32)


def pixel_A_of(folder):
    f = Path(folder) / "recipe.json"
    if not f.exists():
        sys.exit(f"{folder}: recipe.json not found; the pixel size is read from it and is never hard-coded")
    return float(json.loads(f.read_text(encoding="utf-8"))["pixel_A"])


def level_of(m):
    """Level name from meta.csv: 'clean', or the N_e bin ('N100'/'N316'/'N1000', edges at the log midpoints)."""
    if m["group"] == "clean":
        return "clean"
    ne = float(m["N_e"])
    e1, e2 = np.sqrt(NE_LEVELS[0] * NE_LEVELS[1]), np.sqrt(NE_LEVELS[1] * NE_LEVELS[2])
    return "N100" if ne < e1 else ("N316" if ne < e2 else "N1000")


def load_dataset(folder):
    folder = Path(folder)
    meta = read_csv(folder / "meta.csv")
    labels = read_csv(folder / "labels.csv")
    if (folder / "images.tif").exists():
        images = read_stack(folder / "images.tif")
    else:
        images = np.stack([read_frame(folder / m["file"]) for m in meta])
    if len(meta) != len(images):
        sys.exit(f"{folder}: image count {len(images)} differs from meta.csv rows {len(meta)}")
    if [int(m["image_id"]) for m in meta] != list(range(len(meta))):
        sys.exit(f"{folder}: meta.csv image_id must be 0..N-1 in row order")
    # coordinate convention: x_px / y_px are pixel-centre (numpy / atomap). The *_dm columns are +0.5 shifted;
    # verify that, then never touch them again.
    dx = np.array([float(r["x_px_dm"]) - float(r["x_px"]) for r in labels])
    dy = np.array([float(r["y_px_dm"]) - float(r["y_px"]) for r in labels])
    if np.abs(dx - 0.5).max() > 2e-4 or np.abs(dy - 0.5).max() > 2e-4:
        sys.exit(f"{folder}: x_px_dm - x_px != 0.5 (max dev {np.abs(dx - 0.5).max():.5f}, {np.abs(dy - 0.5).max():.5f}); "
                 f"coordinate convention differs from what this script assumes")
    pts = [[] for _ in range(len(images))]
    for r in labels:
        pts[int(r["image_id"])].append((float(r["x_px"]), float(r["y_px"]), r["site"], int(r["layer"][1:])))
    for i, m in enumerate(meta):
        n = int(m["n_In"]) + int(m["n_Se_outer"]) + int(m["n_Se_center"])
        if len(pts[i]) != n:
            sys.exit(f"{folder}: image_id {i} has {len(pts[i])} labels but meta.csv says {n}")
        cnt = {s: sum(1 for p in pts[i] if p[2] == s) for s in SITES}
        if (cnt["In"], cnt["Se_outer"], cnt["Se_center"]) != (int(m["n_In"]), int(m["n_Se_outer"]), int(m["n_Se_center"])):
            sys.exit(f"{folder}: image_id {i} per-site label counts differ from meta.csv")
    return images, meta, pts


def heatmaps(pts, shape, sigma_px):
    """(N, 3, H, W) float16: one channel per site, Gaussians combined with max inside a channel."""
    h, w = shape
    out = np.zeros((len(pts), len(SITES), h, w), np.float16)
    r = int(np.ceil(4 * sigma_px))
    for i, p in enumerate(pts):
        hm = np.zeros((len(SITES), h, w), np.float32)
        for x, y, site, _ in p:
            c0, r0 = int(round(x)), int(round(y))
            ys, xs = np.arange(max(r0 - r, 0), min(r0 + r + 1, h)), np.arange(max(c0 - r, 0), min(c0 + r + 1, w))
            if len(ys) == 0 or len(xs) == 0:
                continue
            g = np.exp(-((xs[None, :] - x) ** 2 + (ys[:, None] - y) ** 2) / (2 * sigma_px ** 2))
            ch = SITES.index(site)
            hm[ch][np.ix_(ys, xs)] = np.maximum(hm[ch][np.ix_(ys, xs)], g)
        out[i] = hm
    return out


def split_stratified(meta, val_frac, test_frac, seed):
    """Fixed-seed random split stratified by thickness x group. Returns (train, val, test) index arrays + strata info."""
    rng = np.random.default_rng(seed)
    strata = {}
    for i, m in enumerate(meta):
        strata.setdefault((m["thickness_nominal_nm"], m["group"]), []).append(i)
    tr, va, te, info = [], [], [], {}
    for key in sorted(strata, key=lambda k: (int(k[0]), k[1])):
        ids = np.array(strata[key])
        ids = ids[rng.permutation(len(ids))]
        n_te, n_va = int(round(len(ids) * test_frac)), int(round(len(ids) * val_frac))
        if len(ids) >= 3:
            n_te, n_va = max(n_te, 1), max(n_va, 1)
        te += list(ids[:n_te])
        va += list(ids[n_te:n_te + n_va])
        tr += list(ids[n_te + n_va:])
        info[f"{key[0]}nm_{key[1]}"] = dict(n=len(ids), train=len(ids) - n_te - n_va, val=n_va, test=n_te)
    return np.array(sorted(tr)), np.array(sorted(va)), np.array(sorted(te)), info


def split_kfold(meta, n_folds, fold, val_of_train, seed):
    """Stratified (thickness x group) K-fold. Test = fold `fold`; validation (early stopping) = val_of_train of the rest."""
    rng = np.random.default_rng(seed)
    strata = {}
    for i, m in enumerate(meta):
        strata.setdefault((m["thickness_nominal_nm"], m["group"]), []).append(i)
    tr, va, te, info = [], [], [], {}
    for key in sorted(strata, key=lambda k: (int(k[0]), k[1])):
        ids = np.array(strata[key])
        ids = ids[rng.permutation(len(ids))]
        f = np.arange(len(ids)) % n_folds                    # balanced fold labels inside the stratum
        test, rest = ids[f == fold], ids[f != fold]
        n_va = max(1, int(round(len(rest) * val_of_train)))
        te += list(test)
        va += list(rest[:n_va])
        tr += list(rest[n_va:])
        info[f"{key[0]}nm_{key[1]}"] = dict(n=len(ids), train=len(rest) - n_va, val=n_va, test=len(test))
    return np.array(sorted(tr)), np.array(sorted(va)), np.array(sorted(te)), info


def split_holdout_thickness(meta, thickness, val_of_train, seed):
    """Test = every image of one nominal thickness; val (early stopping) = val_of_train of each stratum of the rest."""
    rng = np.random.default_rng(seed)
    strata = {}
    for i, m in enumerate(meta):
        strata.setdefault((m["thickness_nominal_nm"], m["group"]), []).append(i)
    tr, va, te, info = [], [], [], {}
    for key in sorted(strata, key=lambda k: (int(k[0]), k[1])):
        ids = np.array(strata[key])
        ids = ids[rng.permutation(len(ids))]
        if int(key[0]) == thickness:
            te += list(ids)
            n_va, n_tr, n_te = 0, 0, len(ids)
        else:
            n_va = max(1, int(round(len(ids) * val_of_train)))
            va += list(ids[:n_va])
            tr += list(ids[n_va:])
            n_tr, n_te = len(ids) - n_va, 0
        info[f"{key[0]}nm_{key[1]}"] = dict(n=len(ids), train=n_tr, val=n_va, test=n_te)
    if not te:
        sys.exit(f"--test-thickness {thickness}: no images of that nominal thickness")
    return np.array(sorted(tr)), np.array(sorted(va)), np.array(sorted(te)), info


def build_unet(base=32, depth=4, out_ch=3):
    import torch
    import torch.nn as nn

    def block(cin, cout):
        return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
                             nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))

    class UNet(nn.Module):
        def __init__(self):
            super().__init__()
            ch = [base * 2 ** k for k in range(depth + 1)]
            self.down = nn.ModuleList([block(1 if k == 0 else ch[k - 1], ch[k]) for k in range(depth)])
            self.pool = nn.MaxPool2d(2)
            self.mid = block(ch[depth - 1], ch[depth])
            self.up = nn.ModuleList([nn.ConvTranspose2d(ch[k + 1], ch[k], 2, stride=2) for k in reversed(range(depth))])
            self.dec = nn.ModuleList([block(2 * ch[k], ch[k]) for k in reversed(range(depth))])
            self.out = nn.Conv2d(ch[0], out_ch, 1)

        def forward(self, x):
            skips = []
            for d in self.down:
                x = d(x)
                skips.append(x)
                x = self.pool(x)
            x = self.mid(x)
            for up, dec, s in zip(self.up, self.dec, reversed(skips)):
                x = dec(torch.cat([up(x), s], 1))
            return self.out(x)

    return UNet()


def peaks_single(hm, thr, min_dist_px):
    """Original single-channel peak finder (max-pool NMS + parabolic sub-pixel refinement). hm: (N, H, W)."""
    import torch
    import torch.nn.functional as F
    t = torch.from_numpy(np.ascontiguousarray(hm, dtype=np.float32))[:, None]
    k = 2 * int(round(min_dist_px / 2)) + 1
    mx = F.max_pool2d(t, k, stride=1, padding=k // 2)
    mask = ((t == mx) & (t > thr))[:, 0].numpy()
    out = []
    H, W = hm.shape[1:]
    for i in range(len(hm)):
        ys, xs = np.nonzero(mask[i])
        h = hm[i]
        res = []
        for y, x in zip(ys, xs):
            dx = dy = 0.0
            if 0 < x < W - 1:
                a, b, c = h[y, x - 1], h[y, x], h[y, x + 1]
                den = a - 2 * b + c
                dx = 0.5 * (a - c) / den if den < 0 else 0.0
            if 0 < y < H - 1:
                a, b, c = h[y - 1, x], h[y, x], h[y + 1, x]
                den = a - 2 * b + c
                dy = 0.5 * (a - c) / den if den < 0 else 0.0
            res.append((x + float(np.clip(dx, -0.5, 0.5)), y + float(np.clip(dy, -0.5, 0.5)), float(h[y, x])))
        res.sort(key=lambda v: -v[2])
        keep = []
        for v in res:
            if all((v[0] - u[0]) ** 2 + (v[1] - u[1]) ** 2 >= min_dist_px ** 2 for u in keep):
                keep.append(v)
        out.append(keep)
    return out


def peaks_from_heatmap(hm, thr, min_dist_px, nms_px):
    """hm: (N, C, H, W). Peaks per channel, then cross-channel NMS (highest score wins within nms_px).
    Returns per image a list of (x, y, score, channel)."""
    per_ch = [peaks_single(hm[:, c], thr, min_dist_px) for c in range(hm.shape[1])]
    out = []
    for i in range(len(hm)):
        allp = sorted(((x, y, s, c) for c in range(hm.shape[1]) for x, y, s in per_ch[c][i]), key=lambda v: -v[2])
        keep = []
        for v in allp:
            if all((v[0] - u[0]) ** 2 + (v[1] - u[1]) ** 2 >= nms_px ** 2 for u in keep):
                keep.append(v)
        out.append(keep)
    return out


def same_class_spacing(pts, px):
    """Nearest same-site column distance (A) for every column of every image, per site."""
    res = {s: [] for s in SITES}
    for p in pts:
        for s in SITES:
            a = np.array([(x, y) for x, y, ss, _ in p if ss == s])
            if len(a) < 2:
                continue
            d = np.hypot(a[:, None, 0] - a[None, :, 0], a[:, None, 1] - a[None, :, 1]) * px
            np.fill_diagonal(d, np.inf)
            res[s].append(d.min(1))
    return {s: np.concatenate(v) for s, v in res.items()}


# ----------------------------------------------------------------------------------------------------------------
# layer frame (from ground truth)
# ----------------------------------------------------------------------------------------------------------------
def _planes(t, L, gap_A):
    order = np.argsort(t)
    brk = np.zeros(len(t), int)
    brk[1:] = np.diff(t[order]) > gap_A
    plane = np.empty(len(t), int)
    plane[order] = np.cumsum(brk)
    npl = plane.max() + 1
    pt = np.array([t[plane == p].mean() for p in range(npl)])
    pl = np.array([np.bincount(L[plane == p]).argmax() for p in range(npl)])
    mixed = sum(len(set(L[plane == p])) > 1 for p in range(npl))
    return plane, pt, pl, mixed


def layer_frame(G, layers, px, gap_A=0.6, ql_gap_A=2.3, nn_A=4.5):
    """u: in-plane unit vector (median of same-layer neighbour vectors); n: perpendicular, oriented so L1 -> L5 is +n.
    Columns are clustered into atomic planes along n; adjacent planes > ql_gap_A apart start a new QL."""
    G = np.asarray(G, float)
    L = np.asarray(layers, int)
    vecs = []
    for k in LAYERS:
        idx = np.nonzero(L == k)[0]
        if len(idx) < 2:
            continue
        d = G[idx][None, :, :] - G[idx][:, None, :]
        dist = np.hypot(d[..., 0], d[..., 1]) * px
        iu = np.triu_indices(len(idx), 1)
        vecs.append(d[iu][dist[iu] < nn_A])
    v = np.concatenate(vecs) if vecs else np.zeros((0, 2))
    if len(v) < 3:
        return None
    ang = np.arctan2(v[:, 1], v[:, 0])
    th = 0.5 * np.arctan2(np.median(np.sin(2 * ang)), np.median(np.cos(2 * ang)))
    u = np.array([np.cos(th), np.sin(th)])
    n = np.array([-np.sin(th), np.cos(th)])
    t = (G @ n) * px
    plane, pt, pl, mixed = _planes(t, L, gap_A)
    close = np.diff(pt) < ql_gap_A
    if np.sign(np.diff(pl)[close]).sum() < 0:
        n, t = -n, -t
        plane, pt, pl, mixed = _planes(t, L, gap_A)
    qlp = np.concatenate([[0], np.cumsum(np.diff(pt) > ql_gap_A)])
    return dict(u=u, n=n, theta=float(np.degrees(np.arctan2(u[1], u[0]))), t=t, plane=plane, plane_t=pt, plane_layer=pl,
                plane_ql=qlp, ql=qlp[plane], mixed=int(mixed))


def gt_pairs(G, layers, fr, px):
    """Ground-truth column pairs: list of (i, j, type, sub, distance_A). i, j index into G."""
    G = np.asarray(G, float)
    L, ql, n = np.asarray(layers, int), fr["ql"], fr["n"]
    d = (G[None, :, :] - G[:, None, :]) * px           # d[i, j] = G[j] - G[i]
    dd, dn = np.hypot(d[..., 0], d[..., 1]), d @ n
    sameql = ql[:, None] == ql[None, :]
    triu = np.triu(np.ones_like(sameql), 1)
    out = []
    for i, j in zip(*np.nonzero(triu & sameql & (L[:, None] == L[None, :]) & (np.abs(dn) < 0.5) & (dd < 4.0))):
        out.append((int(i), int(j), "in-plane", f"L{L[i]}", float(dd[i, j])))
    for i, j in zip(*np.nonzero(sameql & (L[None, :] == L[:, None] + 1) & (dd < 3.0))):
        out.append((int(i), int(j), "out-of-plane", f"L{L[i]}-L{L[j]}", float(abs(dn[i, j]))))
    for i, j in zip(*np.nonzero((L[:, None] == 5) & (L[None, :] == 1) & (ql[None, :] == ql[:, None] + 1) & (dd < 3.5))):
        out.append((int(i), int(j), "vdW", "L5-L1", float(abs(dn[i, j]))))
    return out


def pred_distance(P, i, j, typ, fr, px):
    d = (P[j] - P[i]) * px
    return float(np.hypot(*d)) if typ == "in-plane" else float(abs(d @ fr["n"]))


def fold180(a):
    return (np.asarray(a) + 90.0) % 180.0 - 90.0


def geometry_check(meta, pts, px, tol=0.01, verbose=True):
    """Validate the layer-frame code on the ground truth of every image against the known spacings."""
    sp = {k: [] for k in KNOWN}
    th, rot, bad_frame, mixed, order_bad, nql = [], [], 0, 0, 0, []
    for i, p in enumerate(pts):
        G = np.array([(x, y) for x, y, _, _ in p])
        L = np.array([q[3] for q in p])
        fr = layer_frame(G, L, px)
        if fr is None:
            bad_frame += 1
            continue
        th.append(fr["theta"])
        rot.append(float(meta[i]["rotation_deg"]))
        mixed += fr["mixed"]
        nql.append(int(fr["plane_ql"].max()) + 1)
        pt, pl, qlp = fr["plane_t"], fr["plane_layer"], fr["plane_ql"]
        for a in range(len(pt) - 1):
            gap = pt[a + 1] - pt[a]
            if qlp[a] == qlp[a + 1] and pl[a + 1] == pl[a] + 1:
                sp[f"L{pl[a]}-L{pl[a + 1]}"].append(gap)
            elif qlp[a] != qlp[a + 1] and pl[a] == 5 and pl[a + 1] == 1:
                sp["vdW"].append(gap)
            else:
                order_bad += 1
        sp["in-plane"] += [q[4] for q in gt_pairs(G, L, fr, px) if q[2] == "in-plane"]
    th, rot = np.array(th), np.array(rot)
    res = {}
    ok = True
    if verbose:
        print(f"  layer-frame check on ground truth of {len(pts)} images (frame failed: {bad_frame}, planes with mixed layer labels: {mixed}, "
              f"unexpected adjacent-plane sequences: {order_bad}, QLs per image {min(nql)}..{max(nql)})")
        print(f"  {'quantity':<10} {'known (A)':>10} {'mean (A)':>9} {'std (A)':>8} {'n':>8} {'dev %':>7}")
    for k, ref in KNOWN.items():
        v = np.array(sp[k])
        m = v.mean() if len(v) else np.nan
        dev = (m / ref - 1) * 100
        good = len(v) > 0 and abs(dev) <= tol * 100
        ok &= bool(good)
        res[k] = (m, v.std() if len(v) else np.nan, len(v))
        if verbose:
            print(f"  {k:<10} {ref:10.3f} {m:9.4f} {v.std() if len(v) else np.nan:8.4f} {len(v):8d} {dev:7.2f} {'ok' if good else 'MISMATCH'}")
    for sign, nm in ((1, "u angle - rotation_deg"), (-1, "u angle + rotation_deg")):
        d = fold180(th - sign * rot)
        c = np.median(d)
        dev = fold180(d - c)
        res[nm] = (c, dev.std())
        if verbose:
            print(f"  {nm:<24}: median {c:7.2f} deg, scatter (std about the median) {dev.std():.3f} deg, max |dev| {np.abs(dev).max():.2f} deg")
    ok &= bad_frame == 0 and mixed == 0 and order_bad == 0
    return ok, res


# ----------------------------------------------------------------------------------------------------------------
def write_csv(path, header, rows):
    tmp = Path(str(path) + ".tmp")
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(header)
        wr.writerows(rows)
    tmp.replace(path)


def match(pred, gt, tol_px, margin_px, size):
    from scipy.optimize import linear_sum_assignment
    inside = lambda x, y: margin_px <= x <= size - 1 - margin_px and margin_px <= y <= size - 1 - margin_px
    P = np.array([(x, y) for x, y, _ in pred]) if pred else np.zeros((0, 2))
    G = np.array([(x, y) for x, y, _ in gt]) if gt else np.zeros((0, 2))
    pairs = []
    if len(P) and len(G):
        D = np.hypot(P[:, None, 0] - G[None, :, 0], P[:, None, 1] - G[None, :, 1])
        r, c = linear_sum_assignment(np.where(D <= tol_px, D, 1e6))
        pairs = [(i, j) for i, j in zip(r, c) if D[i, j] <= tol_px]
    mp, mg = {i for i, _ in pairs}, {j for _, j in pairs}
    tp = [(i, j) for i, j in pairs if inside(*G[j])]
    fn = [j for j in range(len(G)) if j not in mg and inside(*G[j])]
    fp = [i for i in range(len(P)) if i not in mp and inside(*P[i])]
    n_gt = sum(1 for j in range(len(G)) if inside(*G[j]))
    return tp, fn, fp, n_gt, P, G


def env_info(torch):
    info = dict(python=sys.version.split()[0], os=f"{platform.system()} {platform.release()}", torch=torch.__version__,
                cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu")
    return info


def split_for(ds_dir, meta, args):
    if args.test_thickness is not None:
        return split_holdout_thickness(meta, args.test_thickness, args.val_of_train, args.split_seed)
    if args.fold is not None:
        return split_kfold(meta, args.n_folds, args.fold, args.val_of_train, args.split_seed)
    return split_stratified(meta, args.val_frac, args.test_frac, args.split_seed)


def train_one(args, dataset, seed):
    import torch
    import torch.nn.functional as F
    ds_dir = DATA_UNET / dataset
    name = f"{dataset}__{args.tag}" if args.tag else dataset
    if args.fold is not None:
        name = f"{name}__fold{args.fold}of{args.n_folds}"
    if args.test_thickness is not None:
        name = f"{name}__hold{args.test_thickness}nm"
    out = MODELS / name / f"seed{seed}"
    if (out / "model.pt").exists() and not args.overwrite:
        old = json.loads((out / "config.json").read_text(encoding="utf-8")).get("train_version", 1) \
            if (out / "config.json").exists() else 0
        if old == TRAIN_VERSION:
            print(f"  {name} seed{seed}: model exists, training skipped")
            return out, False
        print(f"  {name} seed{seed}: model from an older training version ({old}) -> retraining as version {TRAIN_VERSION}")
    dev = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.backends.cudnn.benchmark = True
    t0 = time.perf_counter()
    images, meta, pts = load_dataset(ds_dir)
    px = pixel_A_of(ds_dir)
    hms = heatmaps(pts, images.shape[1:], args.sigma_gt_A / px)
    tr, va, te, info = split_for(ds_dir, meta, args)
    X = torch.from_numpy(images).to(dev, torch.float16)[:, None]
    Y = torch.from_numpy(hms).to(dev)            # (N, 3, H, W) float16; test images are never used below
    va_t = torch.from_numpy(va).to(dev)
    print(f"  {name} seed{seed}: train {len(tr)}, val {len(va)}, test {len(te)} (held out), device {dev}, "
          f"loss {args.loss}, target width {args.sigma_gt_A} A = {args.sigma_gt_A / px:.2f} px, setup {time.perf_counter() - t0:.0f} s", flush=True)

    def loss_fn(p, y, reduction="mean"):
        if args.loss == "l1":
            e = (p - y).abs()
        elif args.loss == "wmse":
            e = (1 + args.wmse_alpha * y) * (p - y) ** 2
        else:
            return F.mse_loss(p, y, reduction=reduction)
        return e.sum() if reduction == "sum" else e.mean()

    model = build_unet(args.base, args.depth, len(SITES)).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=args.lr_patience, min_lr=args.min_lr)
    amp = dev.type == "cuda" and not args.no_amp
    rng = np.random.default_rng(seed)

    def batch(idx):
        x, y = X[idx].float(), Y[idx].float()
        for dim in (-1, -2):
            m = torch.from_numpy(rng.random(len(idx)) < 0.5).to(dev)[:, None, None, None]
            x, y = torch.where(m, x.flip(dim), x), torch.where(m, y.flip(dim), y)
        return x, y

    def new_perm():
        return torch.from_numpy(tr[rng.permutation(len(tr))]).to(dev)

    def val_loss():
        model.eval()
        tot, n = 0.0, 0
        with torch.no_grad(), torch.autocast(dev.type, dtype=torch.bfloat16, enabled=amp):
            for k in range(0, len(va), 64):
                idx = va_t[k:k + 64]
                p = model(X[idx].float()).float()
                tot += loss_fn(p, Y[idx].float(), reduction="sum").item()
                n += p.numel()
        model.train()
        return tot / n

    out.mkdir(parents=True, exist_ok=True)
    log = [["step", "epoch", "train_loss", "val_loss", "lr", "elapsed_s"]]
    best, best_step, bad, run_loss, run_n = np.inf, 0, 0, 0.0, 0
    best_state = None
    model.train()
    perm, pos = new_perm(), 0
    for step in range(1, args.max_steps + 1):
        if pos + args.batch > len(perm):
            perm, pos = new_perm(), 0
        x, y = batch(perm[pos:pos + args.batch])
        pos += args.batch
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=amp):
            loss = loss_fn(model(x).float(), y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        run_loss += loss.detach()
        run_n += 1
        if step % args.eval_every == 0 or step == args.max_steps:
            vl = val_loss()
            log.append([step, f"{step * args.batch / len(tr):.2f}", f"{float(run_loss) / run_n:.6g}", f"{vl:.6g}",
                        f"{opt.param_groups[0]['lr']:.3g}", f"{time.perf_counter() - t0:.0f}"])
            sched.step(vl)
            run_loss, run_n = 0.0, 0
            if vl < best:
                best, best_step, bad = vl, step, 0
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            else:
                bad += 1
            if step % (args.eval_every * 8) == 0 or step == args.max_steps:
                print(f"    step {step}: train {log[-1][2]}, val {vl:.6g} (min {best:.6g} @ {best_step})", flush=True)
            if bad >= args.patience:
                break
    minutes = (time.perf_counter() - t0) / 60
    if best_state is None:
        sys.exit(f"  {name} seed{seed}: validation loss never improved (last {vl}); no model saved")
    split = dict(seed=args.split_seed, val_frac=args.val_frac, test_frac=args.test_frac, fold=args.fold, n_folds=args.n_folds,
                 val_of_train=args.val_of_train if args.fold is not None else None, test_thickness=args.test_thickness, strata=info,
                 stratified_by="thickness_nominal_nm x group",
                 train=[int(meta[i]["image_id"]) for i in tr], val=[int(meta[i]["image_id"]) for i in va],
                 test=[int(meta[i]["image_id"]) for i in te])
    (out / "split.json").write_text(json.dumps(split, indent=1), encoding="utf-8")
    cfg = dict(train_version=TRAIN_VERSION, dataset=dataset, dataset_dir=str(ds_dir), seed=seed, n_train=int(len(tr)), n_val=int(len(va)),
               n_test_heldout=int(len(te)), split_seed=args.split_seed, fold=args.fold, n_folds=args.n_folds, out_ch=len(SITES), sites=list(SITES), pixel_A=px,
               base=args.base, depth=args.depth, sigma_gt_A=args.sigma_gt_A, loss=args.loss,
               wmse_alpha=args.wmse_alpha if args.loss == "wmse" else None, tag=args.tag,
               optimizer="AdamW", lr=args.lr, weight_decay=args.weight_decay, batch=args.batch,
               schedule=f"plateau x0.5 (patience {args.lr_patience} checks, min {args.min_lr})",
               max_steps=args.max_steps, eval_every=args.eval_every, patience=args.patience, stopped_step=step,
               best_step=best_step, best_val_loss=best, amp_bf16=amp, augment="flip lr/ud", minutes=minutes,
               environment=env_info(torch), recipe=json.loads((ds_dir / "recipe.json").read_text(encoding="utf-8")),
               finished=f"{datetime.datetime.now():%Y-%m-%d %H:%M:%S}")
    torch.save({"state_dict": best_state, "config": json.loads(json.dumps(cfg))}, out / "model.pt")
    (out / "config.json").write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")
    with open(out / "train_log.csv", "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows(log)
    print(f"  {name} seed{seed}: training done in {minutes:.1f} min, best step {best_step}/{step}, val loss {best:.6g}", flush=True)
    return out, True


def predict(model, images, dev, batch=32, tta=True):
    import torch
    saved = torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32
    torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = False
    model.eval()
    flips = [(), (-1,), (-2,), (-1, -2)] if tta else [()]
    out = None
    try:
        with torch.no_grad():
            for k in range(0, len(images), batch):
                x = torch.from_numpy(images[k:k + batch]).to(dev)[:, None]
                acc = 0
                for fl in flips:
                    y = model(x.flip(fl) if fl else x).float()
                    acc = acc + (y.flip(fl) if fl else y)
                r = (acc / len(flips)).cpu().numpy()
                if out is None:
                    out = np.empty((len(images),) + r.shape[1:], np.float32)
                out[k:k + batch] = r
    finally:
        torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32 = saved
    return out


def load_model(path, dev):
    import torch
    ck = torch.load(path, map_location=dev, weights_only=True)
    cfg = ck["config"]
    m = build_unet(cfg["base"], cfg["depth"], cfg.get("out_ch", len(SITES))).to(dev)
    m.load_state_dict(ck["state_dict"])
    return m, cfg


def eval_suffix(folder):
    if folder is None:
        return ""
    return f"__{Path(folder).name}"


def resolve_model_dir(model_dir):
    model_dir = Path(model_dir)
    return model_dir if model_dir.is_absolute() else MODELS / model_dir


# ----------------------------------------------------------------------------------------------------------------
# per-image analysis (detection, localization in the layer frame, distances)
# ----------------------------------------------------------------------------------------------------------------
def analyze_image(pred, gt, px, args, size):
    """pred: [(x, y, score, ch)], gt: [(x, y, site, layer)]. Returns dict with matches, frame, per-column and per-pair records."""
    tol, margin = args.tol_A / px, args.margin_A / px
    tp, fn, fp, n_gt, P, G = match([(p[0], p[1], p[2]) for p in pred], [(g[0], g[1], g[2]) for g in gt], tol, margin, size)
    L = np.array([g[3] for g in gt])
    fr = layer_frame(G, L, px)
    cols = []
    for pi, gj in tp:
        e = (P[pi] - G[gj]) * px * 100
        r = dict(status="TP", site=gt[gj][2], layer=int(L[gj]), pred_site=SITES[pred[pi][3]], score=pred[pi][2], x=G[gj, 0], y=G[gj, 1],
                 ex=e[0], ey=e[1], eu=np.nan, en=np.nan, enc=np.nan, ql=-1)
        if fr is not None:
            r["eu"], r["en"], r["ql"] = float(e @ fr["u"]), float(e @ fr["n"]), int(fr["ql"][gj])
            if gt[gj][2] == "Se_outer" and L[gj] in (1, 5):
                r["enc"] = r["en"] * (1.0 if L[gj] == 1 else -1.0)      # + = toward the centre of its own QL
        cols.append(r)
    for gj in fn:
        cols.append(dict(status="FN", site=gt[gj][2], layer=int(L[gj]), pred_site="", score=np.nan, x=G[gj, 0], y=G[gj, 1],
                         ex=np.nan, ey=np.nan, eu=np.nan, en=np.nan, enc=np.nan, ql=int(fr["ql"][gj]) if fr is not None else -1))
    for pi in fp:
        cols.append(dict(status="FP", site="", layer=0, pred_site=SITES[pred[pi][3]], score=pred[pi][2], x=P[pi, 0], y=P[pi, 1],
                         ex=np.nan, ey=np.nan, eu=np.nan, en=np.nan, enc=np.nan, ql=-1))
    pairs = []
    if fr is not None:
        tpmap, fnset = {gj: pi for pi, gj in tp}, set(fn)
        for i, j, typ, sub, dist in gt_pairs(G, L, fr, px):
            r = dict(i=i, j=j, type=typ, sub=sub, gt=dist, pred=np.nan, err=np.nan, ql=int(fr["ql"][i]))
            if i in tpmap and j in tpmap:
                r["status"] = "ok"
                r["pred"] = pred_distance(P, tpmap[i], tpmap[j], typ, fr, px)
                r["err"] = (r["pred"] - dist) * 100
                r["pi"], r["pj"] = tpmap[i], tpmap[j]
            else:
                r["status"] = "lost" if (i in fnset or j in fnset) else "edge"
            pairs.append(r)
    return dict(cols=cols, pairs=pairs, fr=fr, P=P, G=G, tp=tp, fn=fn, fp=fp, n_gt=n_gt, L=L)


def cluster_ci(vals, ids, rng, B=1000):
    """95% CI of the mean, resampling whole images (columns / pairs inside one image are correlated)."""
    vals, ids = np.asarray(vals, float), np.asarray(ids)
    ok = np.isfinite(vals)
    vals, ids = vals[ok], ids[ok]
    if len(vals) == 0:
        return np.nan, np.nan
    u, inv = np.unique(ids, return_inverse=True)
    if len(u) < 2:
        return np.nan, np.nan
    s, c = np.bincount(inv, vals), np.bincount(inv)
    k = rng.integers(0, len(u), (B, len(u)))
    m = s[k].sum(1) / c[k].sum(1)
    return tuple(np.percentile(m, [2.5, 97.5]))


def stat(vals, ids, rng):
    v = np.abs(np.asarray(vals, float))          # errors are reported as absolute values (mean |error|, std of |error|)
    ok = np.isfinite(v)
    if ok.sum() == 0:
        return dict(n=0, mean=np.nan, std=np.nan, rms=np.nan, lo=np.nan, hi=np.nan)
    lo, hi = cluster_ci(v, ids, rng)
    return dict(n=int(ok.sum()), mean=float(v[ok].mean()), std=float(v[ok].std()), rms=float(np.sqrt((v[ok] ** 2).mean())), lo=lo, hi=hi)


SUMMARY_HEAD = ["model", "kind", "level", "item", "n", "mean_abs_pm", "std_abs_pm", "rms_pm", "ci95_lo_pm", "ci95_hi_pm", "detected",
                "detection_rate", "false_per_gt", "n_lost", "n_edge", "n_images", "tta", "eval_version"]


def build_summary(name, C, D, imgs, tta, rng):
    """C: column records, D: pair records, imgs: per-image dict(groups, n_gt) -> rows of eval_summary.csv."""
    rows = []
    f = lambda v: "" if v is None or (isinstance(v, float) and not np.isfinite(v)) else f"{v:.4f}"
    groups = [g for g in IN_RANGE + THICK + ["all"] if any(g in im["groups"] for im in imgs)]
    for g in groups:
        cg = [r for r in C if g in r["groups"]]
        dg = [r for r in D if g in r["groups"]]
        nimg = sum(1 for im in imgs if g in im["groups"])
        base = lambda kind, item: [name, kind, g, item]
        tail = lambda: [nimg, int(tta), EVAL_VERSION]
        n_gt_all = sum(1 for r in cg if r["status"] in ("TP", "FN"))
        for s in SITES + ("all",):
            sel = [r for r in cg if r["status"] in ("TP", "FN") and (s == "all" or r["site"] == s)]
            tp = sum(1 for r in sel if r["status"] == "TP")
            fpn = sum(1 for r in cg if r["status"] == "FP" and (s == "all" or r["pred_site"] == s))
            rows.append(base("detection", s) + [len(sel), "", "", "", "", "", tp, f(tp / max(len(sel), 1)), f(fpn / max(len(sel), 1)), "", ""] + tail())
        tps = [r for r in cg if r["status"] == "TP"]
        ok = sum(1 for r in tps if r["site"] == r["pred_site"])
        rows.append(base("class_accuracy", "all") + [len(tps), "", "", "", "", "", ok, f(ok / max(len(tps), 1)), "", "", ""] + tail())
        for a in SITES:
            na = sum(1 for r in tps if r["site"] == a)
            for b in SITES:
                k = sum(1 for r in tps if r["site"] == a and r["pred_site"] == b)
                rows.append(base("confusion", f"{a}->{b}") + [k, "", "", "", "", "", k, f(k / max(na, 1)), "", "", ""] + tail())
        for key, kind in (("eu", "loc_u"), ("en", "loc_n")):
            for lay in LAYERS + ("all",):
                sel = [r for r in tps if lay == "all" or r["layer"] == lay]
                st = stat([r[key] for r in sel], [r["img"] for r in sel], rng)
                rows.append(base(kind, f"L{lay}" if lay != "all" else "all") + [st["n"], f(st["mean"]), f(st["std"]), f(st["rms"]), f(st["lo"]), f(st["hi"]),
                                                                              "", "", "", "", ""] + tail())
        for lay, it in ((1, "L1"), (5, "L5"), (None, "L1+L5")):
            sel = [r for r in tps if r["site"] == "Se_outer" and (lay is None and r["layer"] in (1, 5) or r["layer"] == lay)]
            st = stat([r["enc"] for r in sel], [r["img"] for r in sel], rng)
            rows.append(base("outerSe_toward_centre", it) + [st["n"], f(st["mean"]), f(st["std"]), f(st["rms"]), f(st["lo"]), f(st["hi"]),
                                                             "", "", "", "", ""] + tail())
        items = [("in-plane", lambda r: r["type"] == "in-plane"), ("out-of-plane", lambda r: r["type"] == "out-of-plane"),
                 ("vdW", lambda r: r["type"] == "vdW")] + [(t, (lambda t: lambda r: r["sub"] == t and r["type"] == "out-of-plane")(t)) for t in OOP_TYPES]
        for it, fn_ in items:
            sel = [r for r in dg if fn_(r)]
            okp = [r for r in sel if r["status"] == "ok"]
            st = stat([r["err"] for r in okp], [r["img"] for r in okp], rng)
            rows.append(base("dist", it) + [st["n"], f(st["mean"]), f(st["std"]), f(st["rms"]), f(st["lo"]), f(st["hi"]), len(okp), "", "",
                                          sum(1 for r in sel if r["status"] == "lost"), sum(1 for r in sel if r["status"] == "edge")] + tail())
    return rows


def evaluate(args, model_dir, quiet=False):
    import torch
    model_dir = resolve_model_dir(model_dir)
    dev = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    model, cfg = load_model(model_dir / "model.pt", dev)
    ds_dir = Path(args.evalset) if args.evalset else Path(cfg["dataset_dir"])
    images, meta, pts = load_dataset(ds_dir)
    px = pixel_A_of(ds_dir)
    if args.evalset:
        ids = np.arange(len(images))
    else:
        ids = np.array(json.loads((model_dir / "split.json").read_text(encoding="utf-8"))["test"])   # held-out test split only
    sfx = eval_suffix(args.evalset)
    t0 = time.perf_counter()
    hm = predict(model, images[ids], dev, tta=not args.no_tta)
    preds = peaks_from_heatmap(hm, args.thr, args.min_dist_A / px, args.nms_A / px)
    size = images.shape[-1]
    C, D, imgs = [], [], []
    for k, i in enumerate(ids):
        m = meta[i]
        groups = [level_of(m), f"T{m['thickness_nominal_nm']}", "all"]
        a = analyze_image(preds[k], pts[i], px, args, size)
        for r in a["cols"]:
            r.update(img=int(i), groups=groups, level=groups[0], thick=m["thickness_nm"])
            C.append(r)
        for r in a["pairs"]:
            r.update(img=int(i), groups=groups, level=groups[0], thick=m["thickness_nm"])
            D.append(r)
        imgs.append(dict(groups=groups, frame_ok=a["fr"] is not None))
    n = lambda v: "" if v is None or (isinstance(v, float) and not np.isfinite(v)) else f"{v:.3f}"
    name = f"{model_dir.parent.name}/{model_dir.name}"
    write_csv(model_dir / f"eval_columns{sfx}.csv",
              ["image_id", "level", "thickness_nm", "status", "site", "layer", "ql", "pred_site", "x_px", "y_px", "err_x_pm", "err_y_pm",
               "err_u_pm", "err_n_pm", "err_n_toward_centre_pm", "score"],
              [[r["img"], r["level"], r["thick"], r["status"], r["site"], r["layer"] or "", r["ql"] if r["ql"] >= 0 else "", r["pred_site"],
                n(r["x"]), n(r["y"]), n(r["ex"]), n(r["ey"]), n(r["eu"]), n(r["en"]), n(r["enc"]), n(r["score"])] for r in C])
    write_csv(model_dir / f"eval_distances{sfx}.csv",
              ["image_id", "level", "thickness_nm", "pair_type", "pair", "ql", "col_i", "col_j", "gt_dist_A", "pred_dist_A", "err_pm", "status"],
              [[r["img"], r["level"], r["thick"], r["type"], r["sub"], r["ql"], r["i"], r["j"], f"{r['gt']:.4f}",
                f"{r['pred']:.4f}" if np.isfinite(r["pred"]) else "", n(r["err"]), r["status"]] for r in D])
    rows = build_summary(name, C, D, imgs, not args.no_tta, np.random.default_rng(0))
    write_csv(model_dir / f"eval_summary{sfx}.csv", SUMMARY_HEAD, rows)
    print(f"  eval {name}: {len(ids)} {'external' if args.evalset else 'held-out test'} images, {px} A/px, flip averaging "
          f"{'on' if not args.no_tta else 'off'}, {time.perf_counter() - t0:.0f} s -> eval_summary{sfx}.csv, eval_columns{sfx}.csv, eval_distances{sfx}.csv")
    if not quiet:
        print_tables(rows)
    return rows


def _lut(rows):
    return {(r[1], r[2], r[3]): r for r in rows}


def _it(k):
    return "all" if k == "all" else f"L{k}"


def print_tables(rows):
    lut = _lut(rows)
    lv = [g for g in IN_RANGE + THICK + ["all"] if ("detection", g, "all") in lut]
    h = lambda r, i: float(r[i]) if r[i] != "" else np.nan
    print("  Level 1 detection (rate / false detections per GT column; class accuracy)")
    print(f"    {'level':<7}" + "".join(f"{s:>20}" for s in SITES + ("all",)) + f"{'class acc':>11}")
    for g in lv:
        print(f"    {g:<7}" + "".join(f"{h(lut[('detection', g, s)], 11):11.4f}/{h(lut[('detection', g, s)], 12):<8.4f}" for s in SITES + ("all",))
              + f"{h(lut[('class_accuracy', g, 'all')], 11):11.4f}")
    for kind, lab in (("loc_u", "u (in-plane)"), ("loc_n", "n (c-axis)")):
        print(f"  Level 2 localization, {lab}: mean |error| / std in pm  (n columns in last col)")
        print(f"    {'level':<7}" + "".join(f"{'L' + str(k):>14}" for k in LAYERS) + f"{'all':>14}")
        for g in lv:
            print(f"    {g:<7}" + "".join(f"{h(lut[(kind, g, _it(k))], 5):7.2f}/{h(lut[(kind, g, _it(k))], 6):<6.1f}" for k in LAYERS + ("all",)))
    print("  Outer Se, |error along n| (pm; direction not distinguished): mean [95% CI] std (n)")
    for g in lv:
        parts = []
        for it in ("L1", "L5", "L1+L5"):
            r = lut[("outerSe_toward_centre", g, it)]
            parts.append(f"{it}: {h(r, 5):6.2f} [{h(r, 8):.2f},{h(r, 9):.2f}] {h(r, 6):5.1f} ({r[4]})")
        print(f"    {g:<7}" + "   ".join(parts))
    print("  Level 3 distance error, |predicted - GT|, mean |error| / std in pm (n pairs; lost to missed detections)")
    its = ("in-plane", "out-of-plane", "vdW")
    print(f"    {'level':<7}" + "".join(f"{i:>34}" for i in its))
    for g in lv:
        print(f"    {g:<7}" + "".join(f"{h(lut[('dist', g, i)], 5):7.2f}/{h(lut[('dist', g, i)], 6):<6.1f}({lut[('dist', g, i)][4]},{lut[('dist', g, i)][13]})".rjust(34)
                                      for i in its))
    print("  Level 3, out-of-plane by layer pair (mean |error| / std pm)")
    print(f"    {'level':<7}" + "".join(f"{t:>14}" for t in OOP_TYPES))
    for g in lv:
        print(f"    {g:<7}" + "".join(f"{h(lut[('dist', g, t)], 5):7.2f}/{h(lut[('dist', g, t)], 6):<6.1f}" for t in OOP_TYPES))


def eval_version(model_dir, sfx=""):
    f = Path(model_dir) / f"eval_summary{sfx}.csv"
    if not f.exists():
        return 0
    r = read_csv(f)
    return int(r[0].get("eval_version") or 1) if r else 0


def summary(args):
    sfx = eval_suffix(args.evalset)
    models = sorted(p.parent for p in MODELS.glob("*/seed*/model.pt"))
    files = [m / f"eval_summary{sfx}.csv" for m in models if eval_version(m, sfx) == EVAL_VERSION]
    todo = [m.relative_to(MODELS).as_posix() for m in models if eval_version(m, sfx) != EVAL_VERSION]
    if todo:
        print(f"No evaluation of the current version ({EVAL_VERSION}) for {todo}: excluded from the table (run --eval-all)")
    if not files:
        sys.exit("No evaluation results of the current version (run --eval-all)")
    rows = [r for f in files for r in read_csv(f)]
    RESULTS.mkdir(parents=True, exist_ok=True)
    write_csv(RESULTS / f"comparison{sfx}.csv", SUMMARY_HEAD, [[r[k] for k in SUMMARY_HEAD] for r in rows])
    print(f"Comparison saved: {RESULTS / f'comparison{sfx}.csv'} ({len(files)} models, eval version {EVAL_VERSION}, "
          f"{'external set ' + Path(args.evalset).name if args.evalset else 'held-out test split'})")
    by = {}
    for r in rows:
        by.setdefault(r["model"].split("/")[0], []).append(r)
    num = lambda r, k: float(r[k]) if r[k] != "" else np.nan
    print(f"{'dataset':<44} {'seeds':>5} {'min det.':>9} {'max false/GT':>12} {'gate':>5}  (levels {', '.join(IN_RANGE)}; "
          f"need min detection >= 0.99 and max false/GT <= 0.01)")
    agg = {}
    for ds, rs in by.items():
        det = [num(r, "detection_rate") for r in rs if r["kind"] == "detection" and r["level"] in IN_RANGE and r["item"] in SITES]
        fp = [num(r, "false_per_gt") for r in rs if r["kind"] == "detection" and r["level"] in IN_RANGE and r["item"] == "all"]
        seeds = {r["model"].split("/")[1] for r in rs}
        ok = min(det) >= 0.99 and max(fp) <= 0.01
        print(f"{ds:<44} {len(seeds):>5} {min(det):9.4f} {max(fp):12.4f} {'pass' if ok else '-':>5}")
        for r in rs:
            agg.setdefault((ds, r["kind"], r["level"], r["item"]), []).append(r)
    for ds in by:
        print(f"\n{ds}: mean over seeds of per-seed values (mean |error| / std in pm)")
        for kind, lab in (("loc_u", "localization u"), ("loc_n", "localization n")):
            print(f"  {lab}")
            print(f"    {'level':<7}" + "".join(f"{'L' + str(k):>14}" for k in LAYERS))
            for g in IN_RANGE + THICK:
                if (ds, kind, g, "L1") not in agg:
                    continue
                cell = lambda k: (np.nanmean([num(r, 'mean_abs_pm') for r in agg[(ds, kind, g, f'L{k}')]]),
                                  np.nanmean([num(r, 'std_abs_pm') for r in agg[(ds, kind, g, f'L{k}')]]))
                print(f"    {g:<7}" + "".join(f"{cell(k)[0]:7.2f}/{cell(k)[1]:<6.1f}" for k in LAYERS))
        print("  distance error (mean |error| / std pm; n pairs per seed)")
        its = ("in-plane", "out-of-plane", "vdW") + OOP_TYPES
        print(f"    {'level':<7}" + "".join(f"{i:>14}" for i in its))
        for g in IN_RANGE + THICK:
            if (ds, "dist", g, "vdW") not in agg:
                continue
            print(f"    {g:<7}" + "".join(
                f"{np.nanmean([num(r, 'mean_abs_pm') for r in agg[(ds, 'dist', g, i)]]):7.2f}/{np.nanmean([num(r, 'std_abs_pm') for r in agg[(ds, 'dist', g, i)]]):<6.1f}"
                for i in its))
        print("  outer Se |error along n| (pm), mean over seeds [min,max over seeds]")
        for g in IN_RANGE + ["all"]:
            if (ds, "outerSe_toward_centre", g, "L1+L5") not in agg:
                continue
            v = [num(r, "mean_abs_pm") for r in agg[(ds, "outerSe_toward_centre", g, "L1+L5")]]
            print(f"    {g:<7} {np.nanmean(v):7.2f} [{np.nanmin(v):.2f}, {np.nanmax(v):.2f}]")


def cv_summary(args):
    """Cross-validation report: per-fold values and mean +- std over folds, from each fold's own held-out test eval."""
    sfx = eval_suffix(args.evalset)
    dirs = sorted(p.parent for p in MODELS.glob("*__fold*of*/seed*/model.pt"))
    groups = {}
    for d in dirs:
        mm = re.fullmatch(r"(.+)__fold(\d+)of(\d+)", d.parent.name)
        if mm and eval_version(d, sfx) == EVAL_VERSION:
            groups.setdefault((mm.group(1), int(mm.group(3))), {})[int(mm.group(2))] = d
    if not groups:
        sys.exit("No evaluated fold models found (train with --fold k, then --eval-all)")
    num = lambda r, k: float(r[k]) if r[k] != "" else np.nan
    out_rows = []
    for (ds, nf), folds in groups.items():
        ks = sorted(folds)
        print(f"\n{ds}: {len(ks)}/{nf} folds evaluated ({ks}); each fold = its own held-out test fold, "
              f"{'external set' if args.evalset else 'test images from split.json'}")
        R = {k: {(r['kind'], r['level'], r['item']): r for r in read_csv(folds[k] / f"eval_summary{sfx}.csv")} for k in ks}
        ntest = {k: int(float(R[k][('detection', 'all', 'all')]['n_images'])) for k in ks}
        print(f"  test images per fold: {ntest}")

        def line(label, kind, level, item, col, fmt="{:+.2f}"):
            v = np.array([num(R[k][(kind, level, item)], col) for k in ks])
            out_rows.append([ds, label, level, item, col] + [f"{x:.5g}" for x in v] + [f"{np.nanmean(v):.5g}", f"{np.nanstd(v, ddof=1) if len(v) > 1 else np.nan:.5g}"])
            return v
        fmt = lambda v: " ".join(f"{x:8.3f}" for x in v) + f" | {np.nanmean(v):8.3f} +- {np.nanstd(v, ddof=1) if len(v) > 1 else float('nan'):.3f}"
        print(f"  {'metric':<44}" + " ".join(f"{'fold' + str(k):>8}" for k in ks) + " |     mean +- std over folds")
        for g in IN_RANGE + ["all"]:
            for s_ in SITES:
                v = line("detection_rate", "detection", g, s_, "detection_rate")
            print(f"  {'detection, ' + g + ' (min over sites)':<44}" + " ".join(
                f"{min(num(R[k][('detection', g, s_)], 'detection_rate') for s_ in SITES):8.4f}" for k in ks))
            v = line("false_per_gt", "detection", g, "all", "false_per_gt")
            print(f"  {'false detections per GT, ' + g:<44}" + fmt(v))
        for kind, lab in (("loc_u", "localization u"), ("loc_n", "localization n")):
            for g in IN_RANGE + ["all"]:
                print(f"  {lab + ' mean |err| pm, ' + g + ' (all layers)':<44}" + fmt(line(kind + "_meanabs", kind, g, "all", "mean_abs_pm")))
                print(f"  {lab + ' std pm, ' + g + ' (all layers)':<44}" + fmt(line(kind + "_std", kind, g, "all", "std_abs_pm")))
            for lay in LAYERS:
                line(kind + "_meanabs", kind, "all", f"L{lay}", "mean_abs_pm")
                v = line(kind + "_std", kind, "all", f"L{lay}", "std_abs_pm")
                print(f"  {lab + ' std pm, L' + str(lay) + ' (all levels)':<44}" + fmt(v))
        for it in ("L1", "L5", "L1+L5"):
            print(f"  {'outer Se |n error| pm, ' + it:<44}" + fmt(line("outerSe_toward_centre", "outerSe_toward_centre", "all", it, "mean_abs_pm")))
        for it in ("in-plane", "out-of-plane", "vdW") + OOP_TYPES:
            print(f"  {'distance mean |err| pm, ' + it:<44}" + fmt(line("dist_meanabs", "dist", "all", it, "mean_abs_pm")))
            print(f"  {'distance std pm, ' + it:<44}" + fmt(line("dist_std", "dist", "all", it, "std_abs_pm")))
            line("dist_lost", "dist", "all", it, "n_lost")
        for g in IN_RANGE + THICK:
            for it in ("in-plane", "out-of-plane", "vdW"):
                line("dist_std", "dist", g, it, "std_abs_pm")
            for lay in LAYERS:
                line("loc_u_std", "loc_u", g, f"L{lay}", "std_abs_pm")
                line("loc_n_std", "loc_n", g, f"L{lay}", "std_abs_pm")
    RESULTS.mkdir(parents=True, exist_ok=True)
    ks_all = max(len(f) for f in groups.values())
    write_csv(RESULTS / "cv_summary.csv", ["dataset", "metric", "level", "item", "column"] + [f"fold{k}" for k in range(ks_all)] + ["mean", "std_over_folds"],
              [r[:5] + r[5:-2] + [""] * (ks_all - len(r[5:-2])) + r[-2:] for r in out_rows])
    print(f"\nsaved {RESULTS / 'cv_summary.csv'}")


# ----------------------------------------------------------------------------------------------------------------
def plot_figures(args, model_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import torch
    model_dir = resolve_model_dir(model_dir)
    dev = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    model, cfg = load_model(model_dir / "model.pt", dev)
    ds_dir = Path(args.evalset) if args.evalset else Path(cfg["dataset_dir"])
    images, meta, pts = load_dataset(ds_dir)
    px = pixel_A_of(ds_dir)
    ids = np.arange(len(images)) if args.evalset else np.array(json.loads((model_dir / "split.json").read_text())["test"])
    clean = [i for i in ids if meta[i]["group"] == "clean"]
    high = [i for i in ids if meta[i]["group"] != "clean"]
    lowne = min(high, key=lambda i: float(meta[i]["N_e"]))
    thick = [i for i in high if meta[i]["thickness_nominal_nm"] == "50" and level_of(meta[i]) == "N316"] or \
            [i for i in high if meta[i]["thickness_nominal_nm"] == "50"]
    picks = [("clean", clean[0]), ("low_Ne", lowne), ("thick", thick[0])]
    fig_dir = model_dir / "figures"
    fig_dir.mkdir(exist_ok=True)
    hm = predict(model, images[[i for _, i in picks]], dev, tta=not args.no_tta)
    preds = peaks_from_heatmap(hm, args.thr, args.min_dist_A / px, args.nms_A / px)
    col = {"In": "#D55E00", "Se_outer": "#0072B2", "Se_center": "#009E73"}
    types = ("in-plane", "out-of-plane", "vdW")
    herr = {t: [] for t in types}
    for (tag, i), pr in zip(picks, preds):
        m = meta[i]
        a = analyze_image(pr, pts[i], px, args, images.shape[-1])
        fig, ax = plt.subplots(1, 2, figsize=(15, 7.5))
        for k in range(2):
            ax[k].imshow(images[i], cmap="gray", vmin=0, vmax=1)
            ax[k].set_xticks([])
            ax[k].set_yticks([])
        for g in pts[i]:
            ax[0].scatter(g[0], g[1], s=60, facecolors="none", edgecolors=col[g[2]], linewidths=1.2)
        for p in pr:
            ax[0].scatter(p[0], p[1], s=28, marker="x", color=col[SITES[p[3]]], linewidths=1.2)
        for s in SITES:
            ax[0].scatter([], [], s=60, facecolors="none", edgecolors=col[s], label=f"{s} (GT circle, prediction x)")
        ax[0].legend(loc="upper right", fontsize=7, framealpha=0.8)
        ax[0].set_title(f"{tag}: image {i}, {m['group']}, {m['thickness_nm'][:4]} nm, N_e {m['N_e'] or '-'}", fontsize=10)
        errs = [r["err"] for r in a["pairs"] if r["status"] == "ok" and r["type"] != "in-plane"]
        vm = max(5.0, float(np.percentile(np.abs(errs), 95))) if errs else 10.0
        cmap = plt.get_cmap("viridis")
        for r in a["pairs"]:
            if r["type"] == "in-plane":
                continue
            if r["status"] == "ok":
                x0, x1 = a["P"][r["pi"]], a["P"][r["pj"]]
                ax[1].plot([x0[0], x1[0]], [x0[1], x1[1]], color=cmap(np.clip(abs(r["err"]) / vm, 0, 1)), lw=2.2)
            elif r["status"] == "lost":
                x0, x1 = a["G"][r["i"]], a["G"][r["j"]]
                ax[1].plot([x0[0], x1[0]], [x0[1], x1[1]], color="0.5", lw=1.2, ls="--")
        sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(0, vm))
        fig.colorbar(sm, ax=ax[1], fraction=0.046, label="|distance error along n| (pm)")
        ax[1].set_title("out-of-plane + vdW pairs (grey dashed: lost to a missed detection)", fontsize=10)
        fig.tight_layout()
        fig.savefig(fig_dir / f"fig_overlay_distmap_{tag}_img{i}.png", dpi=130)
        plt.close(fig)
        for r in a["pairs"]:
            if r["status"] == "ok":
                herr[r["type"]].append((tag, abs(r["err"])))
    fig, ax = plt.subplots(len(picks) + 1, 3, figsize=(12, 3 * (len(picks) + 1)), sharex="col")
    for c, t in enumerate(types):
        for r_, (tag, _) in enumerate(picks + [("all three shown", None)]):
            v = [e for tg, e in herr[t] if tag == "all three shown" or tg == tag]
            ax[r_, c].hist(v, bins=40, color="#0072B2")
            
            ax[r_, c].set_title(f"{t} - {tag}: mean {np.mean(v):.2f}, std {np.std(v):.1f} pm (n={len(v)})" if v else f"{t} - {tag}: none", fontsize=8)
        ax[-1, c].set_xlabel("|distance error| (pm)")
    fig.tight_layout()
    fig.savefig(fig_dir / "fig_distance_error_hist.png", dpi=130)
    plt.close(fig)
    # pooled test-set histograms from the evaluation csv (all held-out images)
    f = model_dir / f"eval_distances{eval_suffix(args.evalset)}.csv"
    if f.exists():
        rows = [r for r in read_csv(f) if r["status"] == "ok"]
        fig, ax = plt.subplots(1, 3, figsize=(12, 3.2))
        for c, t in enumerate(types):
            v = [abs(float(r["err_pm"])) for r in rows if r["pair_type"] == t]
            ax[c].hist(v, bins=60, color="#0072B2")
            
            ax[c].set_title(f"{t}: mean {np.mean(v):.2f}, std {np.std(v):.1f} pm (n={len(v)})", fontsize=9)
            ax[c].set_xlabel("|distance error| (pm)")
        fig.suptitle("whole held-out test set", fontsize=9)
        fig.tight_layout()
        fig.savefig(fig_dir / "fig_distance_error_hist_testset.png", dpi=130)
        plt.close(fig)
    print(f"  figures saved to {fig_dir}: " + ", ".join(p.name for p in sorted(fig_dir.glob('*.png'))))


# ----------------------------------------------------------------------------------------------------------------
def predict_image(args):
    """Sliding-window inference on a large image; output x_px, y_px (original pixel grid), site, score."""
    import torch
    from scipy.ndimage import zoom
    model_dir = resolve_model_dir(args.model)
    dev = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    model, cfg = load_model(model_dir / "model.pt", dev)
    px_train = float(cfg["pixel_A"])
    img = read_frame(args.predict_image)
    if args.normalize:
        lo, hi = np.percentile(img, [1, 99])
        img = (img - lo) / (hi - lo)
    else:
        lo, hi = np.percentile(img, [1, 99])
        print(f"  input percentiles 1/99 = {lo:.3g}/{hi:.3g} (training images: 0/1). Use --normalize if this input is not already normalised.")
    H0, W0 = img.shape
    f = args.pixel_A / px_train
    if abs(f - 1) > 1e-6:
        H1, W1 = int(round(H0 * f)), int(round(W0 * f))
        fy, fx = H1 / H0, W1 / W0
        img = zoom(img, (fy, fx), order=3, mode="grid-mirror", grid_mode=True).astype(np.float32)
        print(f"  resampled {W0}x{H0} @ {args.pixel_A} A/px -> {W1}x{H1} @ {px_train} A/px")
    else:
        fy = fx = 1.0
    H, W = img.shape
    win, stride = 256, 256 - 64
    pad_h, pad_w = max(win - H, 0), max(win - W, 0)
    imgp = np.pad(img, ((0, pad_h), (0, pad_w)), mode="reflect") if (pad_h or pad_w) else img
    Hp, Wp = imgp.shape
    ys = sorted(set(list(range(0, Hp - win + 1, stride)) + [Hp - win]))
    xs = sorted(set(list(range(0, Wp - win + 1, stride)) + [Wp - win]))
    w1 = np.hanning(win + 2)[1:-1].astype(np.float32)
    w1 = 0.02 + 0.98 * w1 / w1.max()                       # centre-weighted, never exactly zero at the border
    w2 = np.outer(w1, w1)
    acc = np.zeros((len(SITES), Hp, Wp), np.float32)
    wsum = np.zeros((Hp, Wp), np.float32)
    tiles = [(y, x) for y in ys for x in xs]
    for k in range(0, len(tiles), 16):
        chunk = tiles[k:k + 16]
        out = predict(model, np.stack([imgp[y:y + win, x:x + win] for y, x in chunk]), dev, tta=not args.no_tta)
        for (y, x), o in zip(chunk, out):
            acc[:, y:y + win, x:x + win] += o * w2
            wsum[y:y + win, x:x + win] += w2
    hm = (acc / wsum)[:, :H, :W]
    pk = peaks_from_heatmap(hm[None], args.thr, args.min_dist_A / px_train, args.nms_A / px_train)[0]
    rows = [[f"{(x + 0.5) / fx - 0.5:.4f}", f"{(y + 0.5) / fy - 0.5:.4f}", SITES[c], f"{s:.4f}"] for x, y, s, c in pk]
    outp = Path(args.out) if args.out else Path(args.predict_image).with_suffix("").with_name(Path(args.predict_image).stem + "_pred.csv")
    write_csv(outp, ["x_px", "y_px", "site", "score"], rows)
    print(f"  {len(tiles)} windows of {win}x{win} (overlap 64 px), {len(rows)} columns "
          f"({', '.join(f'{s}: {sum(1 for r in rows if r[2] == s)}' for s in SITES)}) -> {outp}")


# ----------------------------------------------------------------------------------------------------------------
def check(args):
    missing = []
    for mod in ("torch", "scipy", "PIL"):
        try:
            m = __import__(mod)
            print(f"  {mod} {getattr(m, '__version__', '')}")
        except ImportError:
            missing.append(mod)
    if missing:
        sys.exit(f"Missing packages {missing}: install them (e.g. pip install scipy pillow) and run again")
    import torch
    print("environment:", env_info(torch))
    sets = sorted(p.name for p in DATA_UNET.glob("*") if (p / "meta.csv").exists())
    print(f"datasets in {DATA_UNET}: {sets}")
    ds = DATA_UNET / (args.dataset or DATASET_DEFAULT)
    px = pixel_A_of(ds)
    images, meta, pts = load_dataset(ds)
    print(f"dataset {ds.name}: {len(images)} images {images.shape[1:]}, pixel {px} A (from recipe.json), "
          f"coordinate check x_px_dm - x_px == 0.5 passed, label counts match meta.csv")
    print(f"  image values: min {images.min():.3f}, max {images.max():.3f}, mean {images.mean():.3f} (already normalised, not re-normalised)")
    cnt = {s: sum(int(m[f"n_{s}"]) for m in meta) for s in SITES}
    print(f"  columns: {sum(cnt.values())} total, per image {sum(cnt.values()) / len(meta):.1f} avg; per site {cnt}")
    for key in ("group", "thickness_nominal_nm"):
        c = {}
        for m in meta:
            c[m[key]] = c.get(m[key], 0) + 1
        print(f"  {key}: {dict(sorted(c.items()))}")
    lv = {}
    for m in meta:
        lv[level_of(m)] = lv.get(level_of(m), 0) + 1
    ne = np.array([float(m["N_e"]) for m in meta if m["N_e"] != ""])
    print(f"  level bins (N_e edges {np.sqrt(100 * 316):.0f} / {np.sqrt(316 * 1000):.0f}): {lv}; N_e range {ne.min():.0f}..{ne.max():.0f}")
    sp = same_class_spacing(pts, px)
    for s in SITES:
        v = sp[s]
        print(f"  nearest same-site column distance, {s}: min {v.min():.2f} A, 0.1% {np.percentile(v, 0.1):.2f}, 1% {np.percentile(v, 1):.2f}, "
              f"median {np.median(v):.2f} A")
    allmin = min(sp[s].min() for s in SITES)
    print(f"  -> default within-channel min_dist = {MIN_DIST_A_DEFAULT} A (smallest same-site spacing in the labels is {allmin:.2f} A); "
          f"cross-channel NMS radius {NMS_A} A")
    ok, _ = geometry_check(meta, pts, px)
    print(f"  geometry self-check: {'PASS' if ok else 'FAIL'}")
    tr, va, te, info = split_for(ds, meta, args)
    print(f"  split (seed {args.split_seed}): train {len(tr)}, val {len(va)}, test {len(te)}")
    dev = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    m = build_unet(args.base, args.depth, len(SITES)).to(dev)
    print(f"U-Net: {sum(p.numel() for p in m.parameters()) / 1e6:.2f} M parameters, {len(SITES)} output channels, "
          f"train version {TRAIN_VERSION}, eval version {EVAL_VERSION}")
    opt = torch.optim.AdamW(m.parameters(), lr=args.lr)
    x = torch.randn(args.batch, 1, 256, 256, device=dev)
    amp = dev.type == "cuda" and not args.no_amp
    for k in range(6):
        if k == 1:
            if dev.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=amp):
            loss = m(x).float().pow(2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    if dev.type == "cuda":
        torch.cuda.synchronize()
    per = (time.perf_counter() - t0) / 5
    print(f"one training step (batch {args.batch}, {dev}): {per * 1e3:.0f} ms -> at most {args.max_steps} steps = {per * args.max_steps / 60:.0f} min "
          f"(early stopping usually ends sooner)")
    print("check done (no files written)")
    return 0 if ok else 1


def parse():
    ap = argparse.ArgumentParser(description="In2Se3 U-Net training and evaluation")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--check", action="store_true")
    g.add_argument("--train", action="store_true")
    g.add_argument("--train-all", action="store_true")
    g.add_argument("--eval", action="store_true")
    g.add_argument("--eval-all", action="store_true", help="evaluate only trained models that have no result of the current eval version")
    g.add_argument("--summary", action="store_true")
    g.add_argument("--cv-summary", action="store_true", help="aggregate the __fold<k>of<n> models: per fold and mean +- std over folds")
    g.add_argument("--plot", action="store_true", help="figures for 3 test images (needs --model, or uses seed1 of --dataset)")
    g.add_argument("--predict-image", type=Path, help="sliding-window inference on a (large) tif; needs --model and --pixel-A")
    ap.add_argument("--data-root", type=Path, default=DATA_UNET, help="folder that contains the dataset folders")
    ap.add_argument("--out-root", type=Path, default=OUT_ROOT, help="folder for models/ and results/")
    ap.add_argument("--dataset", help="dataset folder name under --data-root")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2])
    ap.add_argument("--model", help="'<dataset>/seed<k>' under <out-root>/models")
    ap.add_argument("--evalset", type=Path, default=EVAL_DEFAULT,
                    help="external labelled folder (meta.csv, labels.csv, images, recipe.json); default: the held-out test split of the model")
    ap.add_argument("--pixel-A", dest="pixel_A", type=float, help="pixel size of --predict-image in Angstrom")
    ap.add_argument("--normalize", action="store_true", help="--predict-image: apply 1-99 percentile normalisation to the input")
    ap.add_argument("--out", type=Path, help="--predict-image: output csv")
    ap.add_argument("--base", type=int, default=32)
    ap.add_argument("--depth", type=int, default=4)
    ap.add_argument("--sigma-gt-A", dest="sigma_gt_A", type=float, default=0.4)
    ap.add_argument("--loss", choices=["mse", "wmse", "l1"], default="mse", help="training loss (default mse)")
    ap.add_argument("--wmse-alpha", dest="wmse_alpha", type=float, default=9.0, help="wmse weight 1 + alpha * target heatmap")
    ap.add_argument("--tag", help="folder suffix for a model with different settings (models/<dataset>__<tag>); only with --train")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--max-steps", type=int, default=30000)
    ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument("--patience", type=int, default=12, help="validation checks without improvement before early stopping")
    ap.add_argument("--lr-patience", type=int, default=4, help="validation checks without improvement before halving the learning rate")
    ap.add_argument("--min-lr", type=float, default=1e-5)
    ap.add_argument("--val-frac", type=float, default=0.09, help="fraction of ALL images used for validation (early stopping); ~10%% of the 90%% non-test part")
    ap.add_argument("--test-frac", type=float, default=0.10, help="held-out test fraction (9:1 train:test)")
    ap.add_argument("--split-seed", type=int, default=0)
    ap.add_argument("--test-thickness", dest="test_thickness", type=int,
                    help="hold out every image of this nominal thickness (nm) as the test set; model folder gets __hold<t>nm")
    ap.add_argument("--fold", type=int, help="K-fold cross-validation: index of the test fold (0..n-folds-1); model folder gets __fold<k>of<n>")
    ap.add_argument("--n-folds", dest="n_folds", type=int, default=5)
    ap.add_argument("--val-of-train", dest="val_of_train", type=float, default=0.10,
                    help="K-fold only: fraction of the non-test images used for validation / early stopping")
    ap.add_argument("--thr", type=float, default=0.2)
    ap.add_argument("--min-dist-A", dest="min_dist_A", type=float, default=MIN_DIST_A_DEFAULT, help="within-channel peak separation")
    ap.add_argument("--nms-A", dest="nms_A", type=float, default=NMS_A, help="cross-channel NMS radius")
    ap.add_argument("--tol-A", dest="tol_A", type=float, default=0.5)
    ap.add_argument("--margin-A", dest="margin_A", type=float, default=0.8)
    ap.add_argument("--cpu", action="store_true", help="use the CPU even if a GPU exists (testing)")
    ap.add_argument("--no-amp", action="store_true", help="turn off bf16 mixed precision in training (evaluation prediction is always fp32)")
    ap.add_argument("--no-eval", action="store_true", help="skip evaluation after training")
    ap.add_argument("--no-tta", action="store_true", help="turn off flip averaging at evaluation")
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()
    set_roots(a.data_root, a.out_root)
    if a.evalset is not None and not a.evalset.is_absolute():
        a.evalset = Path.cwd() / a.evalset
    if (a.train or a.check or a.plot or a.eval) and not a.dataset and a.model is None:
        a.dataset = DATASET_DEFAULT
    if a.train and not a.dataset:
        ap.error("--train needs --dataset")
    if a.test_thickness is not None and (not a.train or a.fold is not None):
        ap.error("--test-thickness is only used with --train and cannot be combined with --fold")
    if a.fold is not None and (not a.train or not 0 <= a.fold < a.n_folds):
        ap.error("--fold is only used with --train and must be in 0..n-folds-1")
    if a.eval and not a.model:
        ap.error("--eval needs --model")
    if a.predict_image and (not a.model or not a.pixel_A):
        ap.error("--predict-image needs --model and --pixel-A")
    if a.tag is not None and (not a.train or not re.fullmatch(r"[A-Za-z0-9.\-]+", a.tag)):
        ap.error("--tag is only used with --train and may contain only letters, digits, dots and hyphens")
    if (a.train or a.train_all) and not a.tag and (a.loss != "mse" or a.sigma_gt_A != 0.4):
        ap.error("training with settings other than the default (loss mse, target width 0.4 A) needs --tag (so the default model is not overwritten)")
    return a


if __name__ == "__main__":
    A = parse()
    if A.check:
        sys.exit(check(A))
    elif A.summary:
        summary(A)
    elif A.cv_summary:
        cv_summary(A)
    elif A.plot:
        plot_figures(A, A.model or f"{A.dataset}/seed{A.seed}")
    elif A.predict_image:
        predict_image(A)
    elif A.eval:
        evaluate(A, A.model)
    elif A.eval_all:
        sfx = eval_suffix(A.evalset)
        todo = [p.parent for p in sorted(MODELS.glob("*/seed*/model.pt"))
                if A.overwrite or eval_version(p.parent, sfx) != EVAL_VERSION]
        print(f"models to evaluate: {len(todo)} (eval version {EVAL_VERSION}, {'external set ' + A.evalset.name if A.evalset else 'held-out test split'})")
        for k, md in enumerate(todo, 1):
            print(f"[{k}/{len(todo)}]", end="")
            evaluate(A, md)
    else:
        sets = [A.dataset] if A.train else sorted(p.name for p in DATA_UNET.glob("*") if (p / "meta.csv").exists())
        seeds = [A.seed] if A.train else A.seeds
        for ds in sets:
            for sd in seeds:
                md, trained = train_one(A, ds, sd)
                if not A.no_eval and (trained or eval_version(md, eval_suffix(A.evalset)) != EVAL_VERSION):
                    evaluate(A, md)
