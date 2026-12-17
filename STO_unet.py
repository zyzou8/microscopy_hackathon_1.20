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

PROJECT = Path(__file__).resolve().parents[1]
DATA_UNET = PROJECT / "STO_001" / "datasets" / "unet"
EVAL_DEFAULT = PROJECT / "STO_001" / "datasets" / "eval" / "fixed_B200_L7"
MODELS = PROJECT / "STO_001" / "models" / "unet"
RESULTS = PROJECT / "STO_001" / "results" / "unet"
PIXEL_A = 0.10
IN_RANGE = ["3162", "1000", "316", "100"]
TRAIN_VERSION = 1
EVAL_VERSION = 3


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


def load_dataset(folder):
    folder = Path(folder)
    images = read_stack(folder / "images.tif")
    meta = read_csv(folder / "meta.csv")
    labels = read_csv(folder / "labels.csv")
    if len(meta) != len(images):
        sys.exit(f"{folder}: images.tif 쪽 수 {len(images)}와 meta.csv 줄 수 {len(meta)}가 다름")
    pts = [[] for _ in range(len(images))]
    for r in labels:
        pts[int(r["image_id"])].append((float(r["x_px"]), float(r["y_px"]), r["type"]))
    for i, m in enumerate(meta):
        if len(pts[i]) != int(m["n_Sr"]) + int(m["n_TiO"]):
            sys.exit(f"{folder}: image_id {i}의 정답 수가 meta.csv와 다름")
    return images, meta, pts


def heatmaps(pts, shape, sigma_px):
    h, w = shape
    out = np.zeros((len(pts), h, w), np.float16)
    r = int(np.ceil(4 * sigma_px))
    for i, p in enumerate(pts):
        hm = np.zeros((h, w), np.float32)
        for x, y, _ in p:
            c0, r0 = int(round(x)), int(round(y))
            ys, xs = np.arange(max(r0 - r, 0), min(r0 + r + 1, h)), np.arange(max(c0 - r, 0), min(c0 + r + 1, w))
            if len(ys) == 0 or len(xs) == 0:
                continue
            g = np.exp(-((xs[None, :] - x) ** 2 + (ys[:, None] - y) ** 2) / (2 * sigma_px ** 2))
            hm[np.ix_(ys, xs)] = np.maximum(hm[np.ix_(ys, xs)], g)
        out[i] = hm
    return out


def split_by_structure(meta, val_frac):
    seeds = sorted({int(m["src_seed"]) for m in meta})
    n_val = max(1, int(round(len(seeds) * val_frac)))
    val_seeds = seeds[-n_val:]
    val = np.array([int(m["src_seed"]) in val_seeds for m in meta])
    return np.nonzero(~val)[0], np.nonzero(val)[0], val_seeds


def build_unet(base=32, depth=4):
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
            self.out = nn.Conv2d(ch[0], 1, 1)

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


def peaks_from_heatmap(hm, thr, min_dist_px):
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


def lattice_fit(P):
    if len(P) < 6:
        return None
    v = P - P[np.argmin(((P - P.mean(0)) ** 2).sum(1))]
    near = np.argsort(np.hypot(*v.T))[1:9]
    a1 = v[near[0]]
    a2 = next((v[o] for o in near[1:] if abs(a1[0] * v[o][1] - a1[1] * v[o][0]) > 0.5 * np.hypot(*a1) * np.hypot(*v[o])), None)
    if a2 is None:
        return None
    A, origin = np.array([a1, a2]).T, P[np.argmin(((P - P.mean(0)) ** 2).sum(1))]
    for _ in range(2):
        n = np.round(np.linalg.solve(A, (P - origin).T)).T
        X = np.c_[n, np.ones(len(n))]
        coef, *_ = np.linalg.lstsq(X, P, rcond=None)
        A, origin = coef[:2].T, coef[2]
    return X @ coef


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


def train_one(args, dataset, seed):
    import torch
    import torch.nn.functional as F
    ds_dir = DATA_UNET / dataset
    name = f"{dataset}__{args.tag}" if args.tag else dataset
    out = MODELS / name / f"seed{seed}"
    if (out / "model.pt").exists() and not args.overwrite:
        old = json.loads((out / "config.json").read_text(encoding="utf-8")).get("train_version", 1) \
            if (out / "config.json").exists() else 0
        if old == TRAIN_VERSION:
            print(f"  {name} seed{seed}: 모델 있음, 학습 건너뜀")
            return out, False
        print(f"  {name} seed{seed}: 이전 학습 버전({old}) 모델 → 버전 {TRAIN_VERSION}로 다시 학습")
    dev = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.backends.cudnn.benchmark = True
    t0 = time.perf_counter()
    images, meta, pts = load_dataset(ds_dir)
    hms = heatmaps(pts, images.shape[1:], args.sigma_gt_A / PIXEL_A)
    tr, va, val_seeds = split_by_structure(meta, args.val_frac)
    X = torch.from_numpy(images).to(dev, torch.float16)[:, None]
    Y = torch.from_numpy(hms).to(dev)[:, None]
    va_t = torch.from_numpy(va).to(dev)
    print(f"  {name} seed{seed}: 학습 {len(tr)}장, 검증 {len(va)}장(원본 seed {val_seeds}), 장치 {dev}, "
          f"손실 {args.loss}, 정답 폭 {args.sigma_gt_A} Å, 준비 {time.perf_counter() - t0:.0f} s", flush=True)

    def loss_fn(p, y, reduction="mean"):
        if args.loss == "l1":
            e = (p - y).abs()
        elif args.loss == "wmse":
            e = (1 + args.wmse_alpha * y) * (p - y) ** 2
        else:
            return F.mse_loss(p, y, reduction=reduction)
        return e.sum() if reduction == "sum" else e.mean()

    model = build_unet(args.base, args.depth).to(dev)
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
            if step % (args.eval_every * 8) == 0:
                print(f"    단계 {step}: 학습 {log[-1][2]}, 검증 {vl:.6g}(최소 {best:.6g} @ {best_step})", flush=True)
            if bad >= args.patience:
                break
    minutes = (time.perf_counter() - t0) / 60
    cfg = dict(train_version=TRAIN_VERSION, dataset=dataset, dataset_dir=str(ds_dir), seed=seed, n_train=int(len(tr)), n_val=int(len(va)),
               val_seeds=val_seeds, base=args.base, depth=args.depth, sigma_gt_A=args.sigma_gt_A, loss=args.loss,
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
    print(f"  {name} seed{seed}: 학습 끝 {minutes:.1f}분, 최적 단계 {best_step}/{step}, 검증 손실 {best:.6g}", flush=True)
    return out, True


def predict(model, images, dev, batch=32, tta=True):
    import torch
    saved = torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32
    torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = False
    model.eval()
    flips = [(), (-1,), (-2,), (-1, -2)] if tta else [()]
    out = np.empty(images.shape, np.float32)
    try:
        with torch.no_grad():
            for k in range(0, len(images), batch):
                x = torch.from_numpy(images[k:k + batch]).to(dev)[:, None]
                acc = 0
                for fl in flips:
                    y = model(x.flip(fl) if fl else x).float()
                    acc = acc + (y.flip(fl) if fl else y)
                out[k:k + batch] = (acc / len(flips))[:, 0].cpu().numpy()
    finally:
        torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32 = saved
    return out


def load_model(path, dev):
    import torch
    ck = torch.load(path, map_location=dev, weights_only=True)
    cfg = ck["config"]
    m = build_unet(cfg["base"], cfg["depth"]).to(dev)
    m.load_state_dict(ck["state_dict"])
    return m, cfg


def evalset_pixel_A(folder):
    f = Path(folder) / "recipe.json"
    if f.exists():
        return float(json.loads(f.read_text(encoding="utf-8")).get("pixel_A", PIXEL_A))
    return PIXEL_A


def eval_suffix(folder):
    folder = Path(folder)
    if not folder.is_absolute():
        folder = PROJECT / folder
    return "" if folder.resolve() == EVAL_DEFAULT.resolve() else f"__{folder.name}"


def evaluate(args, model_dir):
    import torch
    model_dir = Path(model_dir)
    if not model_dir.is_absolute():
        model_dir = MODELS / model_dir
    dev = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    model, cfg = load_model(model_dir / "model.pt", dev)
    images, meta, pts = load_dataset(args.evalset)
    px = evalset_pixel_A(args.evalset)
    sfx = eval_suffix(args.evalset)
    t0 = time.perf_counter()
    hm = predict(model, images, dev, tta=not args.no_tta)
    preds = peaks_from_heatmap(hm, args.thr, args.min_dist_A / px)
    tol, margin, size = args.tol_A / px, args.margin_A / px, images.shape[-1]
    yy, xx = np.mgrid[0:images.shape[1], 0:images.shape[2]]
    rows, agg = [], {}
    for i, m in enumerate(meta):
        lev = m["level"] or m["group"]
        tp, fn, fp, n_gt, P, G = match(preds[i], pts[i], tol, margin, size)
        a = agg.setdefault(lev, {t: dict(tp=0, fn=0, e=[], dpg=0.0, dgg=0.0, nd=0) for t in ("Sr", "TiO")} | {"fp": 0, "n_gt": 0})
        a["fp"] += len(fp)
        a["n_gt"] += n_gt
        fit = {}
        for t in ("Sr", "TiO"):
            idx = [j for j in range(len(G)) if pts[i][j][2] == t]
            f_ = lattice_fit(G[idx]) if idx else None
            if f_ is not None:
                fit.update({j: f_[k] for k, j in enumerate(idx)})
        for pi, gj in tp:
            t = pts[i][gj][2]
            ex, ey = (P[pi, 0] - G[gj, 0]) * px * 100, (P[pi, 1] - G[gj, 1]) * px * 100
            a[t]["tp"] += 1
            a[t]["e"].append((ex, ey))
            dg = dp = ("", "")
            if gj in fit:
                g_, p_ = (G[gj] - fit[gj]) * px * 100, (P[pi] - fit[gj]) * px * 100
                a[t]["dpg"] += float(g_ @ p_)
                a[t]["dgg"] += float(g_ @ g_)
                a[t]["nd"] += 1
                dg, dp = (f"{g_[0]:.3f}", f"{g_[1]:.3f}"), (f"{p_[0]:.3f}", f"{p_[1]:.3f}")
            rows.append([i, lev, t, "TP", f"{ex:.3f}", f"{ey:.3f}", f"{preds[i][pi][2]:.4f}", m["thickness_nm"], m["rotation_deg"],
                         *dg, *dp])
        for gj in fn:
            t = pts[i][gj][2]
            a[t]["fn"] += 1
            v = hm[i][(xx - G[gj, 0]) ** 2 + (yy - G[gj, 1]) ** 2 <= tol ** 2].max()
            rows.append([i, lev, t, "FN", "", "", f"{v:.4f}", m["thickness_nm"], m["rotation_deg"], "", "", "", ""])
        for pi in fp:
            rows.append([i, lev, "", "FP", "", "", f"{preds[i][pi][2]:.4f}", m["thickness_nm"], m["rotation_deg"], "", "", "", ""])
    head = ["model", "level", "type", "n_gt", "detected", "detection_rate", "false_per_gt", "bias_x_pm", "bias_y_pm",
            "prec_x_pm", "prec_y_pm", "rms_pm", "disp_slope", "disp_rms_gt_pm", "tta", "eval_version"]
    summ = []
    name = f"{model_dir.parent.name}/{model_dir.name}"
    for lev, a in agg.items():
        for t in ("Sr", "TiO"):
            e = np.array(a[t]["e"]) if a[t]["e"] else np.zeros((0, 2))
            n = a[t]["tp"] + a[t]["fn"]
            b = e.mean(0) if len(e) else [np.nan, np.nan]
            s = e.std(0) if len(e) else [np.nan, np.nan]
            rms = float(np.sqrt((e ** 2).sum(1).mean())) if len(e) else np.nan
            slope = a[t]["dpg"] / a[t]["dgg"] if a[t]["dgg"] > 0 else np.nan
            drms = np.sqrt(a[t]["dgg"] / (2 * a[t]["nd"])) if a[t]["nd"] else np.nan
            summ.append([name, lev, t, n, a[t]["tp"], f"{a[t]['tp'] / max(n, 1):.5f}", f"{a['fp'] / max(a['n_gt'], 1):.5f}",
                         f"{b[0]:.3f}", f"{b[1]:.3f}", f"{s[0]:.3f}", f"{s[1]:.3f}", f"{rms:.3f}", f"{slope:.4f}", f"{drms:.3f}",
                         int(not args.no_tta), EVAL_VERSION])
    write_csv(model_dir / f"eval_columns{sfx}.csv", ["image_id", "level", "type", "status", "err_x_pm", "err_y_pm", "score",
                                                     "thickness_nm", "rotation_deg", "gt_dx_pm", "gt_dy_pm", "pred_dx_pm",
                                                     "pred_dy_pm"], rows)
    write_csv(model_dir / f"eval_summary{sfx}.csv", head, summ)
    print(f"  평가 {name}: {len(images)}장, 화소 {px} Å/px, 뒤집기 평균 {'사용' if not args.no_tta else '안 함'}, "
          f"{time.perf_counter() - t0:.0f} s → eval_summary{sfx}.csv")
    print(f"    {'수준':>6} {'종류':>4} {'검출률':>8} {'가짜/정답':>9} {'편향 x/y(pm)':>14} {'정밀도 x/y(pm)':>15} {'변위 기울기':>8}")
    for r in summ:
        print(f"    {r[1]:>6} {r[2]:>4} {float(r[5]):8.4f} {float(r[6]):9.4f} {float(r[7]):6.2f}/{float(r[8]):<6.2f} "
              f"{float(r[9]):7.2f}/{float(r[10]):<6.2f} {float(r[12]):8.3f}")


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
        print(f"현재 평가 버전({EVAL_VERSION}) 결과가 없어 비교표에서 제외: {todo} (--eval-all로 평가)")
    if not files:
        sys.exit("현재 평가 버전의 평가 결과가 없음(--eval-all로 평가)")
    rows = [r for f in files for r in read_csv(f)]
    RESULTS.mkdir(parents=True, exist_ok=True)
    keys = list(rows[0].keys())
    write_csv(RESULTS / f"comparison{sfx}.csv", keys, [[r[k] for k in keys] for r in rows])
    by = {}
    for r in rows:
        ds = r["model"].split("/")[0]
        if r["level"] in IN_RANGE:
            d = by.setdefault(ds, dict(det=[], fp=[], tio=[], sr=[], seeds=set(), s1000=[], s100=[]))
            d["seeds"].add(r["model"].split("/")[1])
            d["det"].append(float(r["detection_rate"]))
            if r["type"] == "TiO":
                d["fp"].append(float(r["false_per_gt"]))
                if r["level"] == "1000":
                    d["s1000"].append(float(r["disp_slope"]))
                if r["level"] == "100":
                    d["s100"].append(float(r["disp_slope"]))
                d["tio"].append(np.hypot(float(r["prec_x_pm"]), float(r["prec_y_pm"])) / np.sqrt(2))
            else:
                d["sr"].append(np.hypot(float(r["prec_x_pm"]), float(r["prec_y_pm"])) / np.sqrt(2))
    print(f"비교표 저장: {RESULTS / f'comparison{sfx}.csv'} (모델 {len(files)}개, 평가 버전 {EVAL_VERSION}, 평가 세트 {Path(args.evalset).name})")
    print(f"{'데이터셋':<38} {'seed':>4} {'최저 검출률':>10} {'최대 가짜/정답':>13} {'TiO 정밀도':>10} {'Sr 정밀도':>9} {'관문':>4}"
          f" {'TiO 변위 기울기(N_e 1000/100)':>26}")
    order = sorted(by.items(), key=lambda kv: np.mean(kv[1]["tio"]))
    for ds, d in order:
        ok = min(d["det"]) >= 0.99 and max(d["fp"]) <= 0.01
        print(f"{ds:<38} {len(d['seeds']):>4} {min(d['det']):10.4f} {max(d['fp']):13.4f} {np.mean(d['tio']):9.2f}pm "
              f"{np.mean(d['sr']):8.2f}pm {'통과' if ok else '-':>4} {np.mean(d['s1000']):17.3f} / {np.mean(d['s100']):.3f}")


def check(args):
    missing = []
    for mod in ("torch", "scipy", "PIL"):
        try:
            m = __import__(mod)
            print(f"  {mod} {getattr(m, '__version__', '')}")
        except ImportError:
            missing.append(mod)
    if missing:
        sys.exit(f"없는 패키지 {missing}: qlunet 환경에서 pip install scipy pillow 후 다시 실행")
    import torch
    print("환경:", env_info(torch))
    sets = sorted(p.name for p in DATA_UNET.glob("*") if (p / "images.tif").exists())
    print(f"U-Net 데이터셋 {len(sets)}개: {sets}")
    print(f"평가 세트: {args.evalset} ({'있음' if (Path(args.evalset) / 'images.tif').exists() else '없음'})")
    dev = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    m = build_unet(args.base, args.depth).to(dev)
    print(f"U-Net 파라미터 {sum(p.numel() for p in m.parameters()) / 1e6:.2f} M, 학습 버전 {TRAIN_VERSION}, 평가 버전 {EVAL_VERSION}")
    opt = torch.optim.AdamW(m.parameters(), lr=args.lr)
    x = torch.randn(args.batch, 1, 192, 192, device=dev)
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
    print(f"학습 1단계(묶음 {args.batch}) {per * 1e3:.0f} ms → 최대 {args.max_steps}단계 {per * args.max_steps / 60:.0f}분")
    print("확인 끝(저장된 파일 없음)")


def parse():
    ap = argparse.ArgumentParser(description="STO U-Net 학습·평가")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--check", action="store_true")
    g.add_argument("--train", action="store_true")
    g.add_argument("--train-all", action="store_true")
    g.add_argument("--eval", action="store_true")
    g.add_argument("--eval-all", action="store_true", help="학습된 모델 중 현재 평가 버전 결과가 없는 것만 평가")
    g.add_argument("--summary", action="store_true")
    ap.add_argument("--dataset", help="STO_001\\datasets\\unet 아래 폴더 이름")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2])
    ap.add_argument("--model", help="STO_001\\models\\unet 아래 '<데이터셋>\\seed<k>'")
    ap.add_argument("--evalset", type=Path, default=EVAL_DEFAULT)
    ap.add_argument("--base", type=int, default=32)
    ap.add_argument("--depth", type=int, default=4)
    ap.add_argument("--sigma-gt-A", dest="sigma_gt_A", type=float, default=0.4)
    ap.add_argument("--loss", choices=["mse", "wmse", "l1"], default="mse", help="학습 손실(기본 mse)")
    ap.add_argument("--wmse-alpha", dest="wmse_alpha", type=float, default=9.0, help="wmse 가중치 1 + α × 정답 히트맵의 α")
    ap.add_argument("--tag", help="설정이 다른 모델의 폴더 꼬리표(models\\unet\\<데이터셋>__<태그>). --train과 함께만 사용")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--max-steps", type=int, default=30000)
    ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument("--patience", type=int, default=12, help="검증 손실 연속 미개선 확인 횟수(조기 종료)")
    ap.add_argument("--lr-patience", type=int, default=4, help="검증 손실 연속 미개선 확인 횟수(학습률 절반)")
    ap.add_argument("--min-lr", type=float, default=1e-5)
    ap.add_argument("--val-frac", type=float, default=1 / 6)
    ap.add_argument("--thr", type=float, default=0.2)
    ap.add_argument("--min-dist-A", dest="min_dist_A", type=float, default=1.5)
    ap.add_argument("--tol-A", dest="tol_A", type=float, default=0.5)
    ap.add_argument("--margin-A", dest="margin_A", type=float, default=0.8)
    ap.add_argument("--cpu", action="store_true", help="GPU가 있어도 CPU 사용(시험용)")
    ap.add_argument("--no-amp", action="store_true", help="학습 시 bf16 혼합 정밀도 끄기(평가 예측은 항상 32비트)")
    ap.add_argument("--no-eval", action="store_true", help="학습 후 평가 생략")
    ap.add_argument("--no-tta", action="store_true", help="평가 시 뒤집기 평균 끄기")
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()
    if not a.evalset.is_absolute():
        a.evalset = PROJECT / a.evalset
    if a.train and not a.dataset:
        ap.error("--train에는 --dataset 필요")
    if a.eval and not a.model:
        ap.error("--eval에는 --model 필요")
    if a.tag is not None and (not a.train or not re.fullmatch(r"[A-Za-z0-9.\-]+", a.tag)):
        ap.error("--tag는 --train과 함께만 쓰고, 영문·숫자·점·붙임표만 사용")
    if (a.train or a.train_all) and not a.tag and (a.loss != "mse" or a.sigma_gt_A != 0.4):
        ap.error("기본 설정(손실 mse, 정답 폭 0.4 Å)과 다른 학습에는 --tag 필요(기본 설정 모델을 덮어쓰지 않도록)")
    return a


if __name__ == "__main__":
    A = parse()
    if A.check:
        check(A)
    elif A.summary:
        summary(A)
    elif A.eval:
        evaluate(A, A.model)
    elif A.eval_all:
        sfx = eval_suffix(A.evalset)
        todo = [p.parent for p in sorted(MODELS.glob("*/seed*/model.pt"))
                if A.overwrite or eval_version(p.parent, sfx) != EVAL_VERSION]
        print(f"평가할 모델 {len(todo)}개(평가 버전 {EVAL_VERSION}, 평가 세트 {Path(A.evalset).name})")
        for k, md in enumerate(todo, 1):
            print(f"[{k}/{len(todo)}]", end="")
            evaluate(A, md)
    else:
        sets = [A.dataset] if A.train else sorted(p.name for p in DATA_UNET.glob("*") if (p / "images.tif").exists())
        seeds = [A.seed] if A.train else A.seeds
        for ds in sets:
            for sd in seeds:
                md, trained = train_one(A, ds, sd)
                if not A.no_eval and (trained or eval_version(md, eval_suffix(A.evalset)) != EVAL_VERSION):
                    if (Path(A.evalset) / "images.tif").exists():
                        evaluate(A, md)
                    else:
                        print(f"  평가 세트 없음({A.evalset}): 평가 건너뜀")
