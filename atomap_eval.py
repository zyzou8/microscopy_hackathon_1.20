"""Atomap baseline for challenge 1.20, scored with the same code as the U-Net (In2Se3_unet.analyze_image / build_summary).

Settings are fixed before any scoring (atomap tutorial workflow):
  * image offset so that its minimum is 0 (the fix atomap's own warning prescribes; the data are 1-99 percentile normalised)
  * peak finding: am.get_atom_positions(separation=SEP_PX, pca=True, subtract_background=True)
    SEP_PX is chosen ONLY from detection counts (atomap tutorial: pick the separation that finds every column), never
    from localization errors. 12 px (0.7 x the 17.5 px In-Se_outer spacing) missed ~half the columns, because
    peak_local_max uses a square window and diagonal neighbours are only ~12 px apart per axis.
    Detection check on images 136, 921, 213, 0, 1, 3 (TP/FN/FP summed): sep 6 -> 521/16/79, sep 8 -> 443/94/14,
    sep 10 -> 363/174/1. No value finds all columns without false peaks at low dose; 6 px (most columns found) is used.
  * refinement: Sublattice -> find_nearest_neighbors -> refine_atom_positions_using_center_of_mass
                -> refine_atom_positions_using_2d_gaussian (atomap defaults: percent_to_nn 0.40, one Gaussian per column,
                   neighbouring columns not modelled)
Modes
  own    : atomap finds the columns itself (detection + localization), as a user would run it
  oracle : 2D-Gaussian refinement started from the true column positions (no peak finding, no CoM step),
           isolating the fitting bias (e.g. the outer-Se pull) from detection
Atomap does not assign species, so class accuracy is not reported for it (pred_site is written as 'NA').

Usage (one shard of a Slurm array):  python atomap_eval.py --mode own --shard 0 --n-shards 20
Merge after all shards:              python atomap_eval.py --mode own --merge
"""
import argparse
import json
import pickle
import sys
import time
import warnings
from pathlib import Path
from types import SimpleNamespace

import numpy as np

PROJECT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT))
import In2Se3_unet as U  # noqa: E402  (only numpy/scipy parts are used; torch is never imported)

DS = PROJECT / "datasets_In2Se3" / "N1000_clean10_low0_high90"
OUT = PROJECT / "In2Se3_runs" / "models" / "atomap"
SEP_PX = 6
ARGS = SimpleNamespace(tol_A=0.5, margin_A=0.8)


def run_atomap(img, mode, gt_xy):
    import atomap.api as am
    import hyperspy.api as hs
    img = img.astype(np.float64)
    s = hs.signals.Signal2D(img - img.min())
    if mode == "own":
        pos = am.get_atom_positions(s, separation=SEP_PX, pca=True, subtract_background=True)
    else:
        pos = np.asarray(gt_xy, float)
    sub = am.Sublattice(pos, image=s.data)
    sub.find_nearest_neighbors()
    if mode == "own":
        sub.refine_atom_positions_using_center_of_mass(show_progressbar=False)
    sub.refine_atom_positions_using_2d_gaussian(show_progressbar=False)
    return np.asarray(sub.atom_positions, float)       # (n, 2) x, y in pixel-centre coordinates


def shard(args):
    images, meta, pts = U.load_dataset(DS)
    ids = [i for i in range(len(images)) if i % args.n_shards == args.shard]
    out = OUT / args.mode / "shards"
    out.mkdir(parents=True, exist_ok=True)
    res = {}
    t0 = time.perf_counter()
    for i in ids:
        gt_xy = [(x, y) for x, y, _, _ in pts[i]]
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                P = run_atomap(images[i], args.mode, gt_xy)
            err = ""
        except Exception as e:                           # record, never hide
            P, err = np.zeros((0, 2)), repr(e)
        res[i] = dict(P=P, err=err)
    with open(out / f"shard{args.shard:03d}.pkl", "wb") as f:
        pickle.dump(res, f)
    print(f"shard {args.shard}: {len(ids)} images, {time.perf_counter() - t0:.0f} s, errors {sum(1 for v in res.values() if v['err'])}")


def merge(args):
    images, meta, pts = U.load_dataset(DS)
    px = U.pixel_A_of(DS)
    size = images.shape[-1]
    res = {}
    for f in sorted((OUT / args.mode / "shards").glob("shard*.pkl")):
        res.update(pickle.load(open(f, "rb")))
    missing = [i for i in range(len(images)) if i not in res]
    if missing:
        sys.exit(f"{len(missing)} images missing, e.g. {missing[:5]}")
    C, D, imgs = [], [], []
    failed = [i for i, v in res.items() if v["err"]]
    for i in range(len(images)):
        m = meta[i]
        groups = [U.level_of(m), f"T{m['thickness_nominal_nm']}", "all"]
        pred = [(x, y, 1.0, 0) for x, y in res[i]["P"]]
        a = U.analyze_image(pred, pts[i], px, ARGS, size)
        for r in a["cols"]:
            if r["status"] != "FN":
                r["pred_site"] = "NA"
            r.update(img=i, groups=groups, level=groups[0], thick=m["thickness_nm"])
            C.append(r)
        for r in a["pairs"]:
            r.update(img=i, groups=groups, level=groups[0], thick=m["thickness_nm"])
            D.append(r)
        imgs.append(dict(groups=groups, frame_ok=a["fr"] is not None))
    d = OUT / args.mode
    n = lambda v: "" if v is None or (isinstance(v, float) and not np.isfinite(v)) else f"{v:.3f}"
    U.write_csv(d / "eval_columns.csv",
                ["image_id", "level", "thickness_nm", "status", "site", "layer", "ql", "pred_site", "x_px", "y_px", "err_x_pm", "err_y_pm",
                 "err_u_pm", "err_n_pm", "err_n_toward_centre_pm", "score"],
                [[r["img"], r["level"], r["thick"], r["status"], r["site"], r["layer"] or "", r["ql"] if r["ql"] >= 0 else "", r["pred_site"],
                  n(r["x"]), n(r["y"]), n(r["ex"]), n(r["ey"]), n(r["eu"]), n(r["en"]), n(r["enc"]), n(r["score"])] for r in C])
    U.write_csv(d / "eval_distances.csv",
                ["image_id", "level", "thickness_nm", "pair_type", "pair", "ql", "col_i", "col_j", "gt_dist_A", "pred_dist_A", "err_pm", "status"],
                [[r["img"], r["level"], r["thick"], r["type"], r["sub"], r["ql"], r["i"], r["j"], f"{r['gt']:.4f}",
                  f"{r['pred']:.4f}" if np.isfinite(r["pred"]) else "", n(r["err"]), r["status"]] for r in D])
    rows = U.build_summary(f"atomap/{args.mode}", C, D, imgs, False, np.random.default_rng(0))
    U.write_csv(d / "eval_summary.csv", U.SUMMARY_HEAD, rows)
    (d / "settings.json").write_text(json.dumps(dict(mode=args.mode, separation_px=SEP_PX, pca=True, subtract_background=True,
                                                     com_refine=args.mode == "own", gauss_refine=True, percent_to_nn=0.40,
                                                     tol_A=ARGS.tol_A, margin_A=ARGS.margin_A, images=len(images), failed=failed), indent=1))
    print(f"merged {args.mode}: {len(images)} images, failed {len(failed)} -> {d}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["own", "oracle"], required=True)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--n-shards", type=int, default=1)
    ap.add_argument("--merge", action="store_true")
    ap.add_argument("--only", type=int, nargs="*", help="debug: run these image ids and print errors")
    ap.add_argument("--sep", type=int, default=None, help="peak separation in px (default SEP_PX)")
    a = ap.parse_args()
    if a.sep is not None:
        SEP_PX = a.sep
    if a.only:
        images, meta, pts = U.load_dataset(DS)
        px = U.pixel_A_of(DS)
        for i in a.only:
            t0 = time.perf_counter()
            P = run_atomap(images[i], a.mode, [(x, y) for x, y, _, _ in pts[i]])
            r = U.analyze_image([(x, y, 1.0, 0) for x, y in P], pts[i], px, ARGS, images.shape[-1])
            tp = [c for c in r["cols"] if c["status"] == "TP"]
            enc = [c["enc"] for c in tp if np.isfinite(c["enc"])]
            msg = f"img {i} ({U.level_of(meta[i])}, {meta[i]['thickness_nominal_nm']} nm): sep {SEP_PX}, found {len(P)}, TP {len(tp)}, FN {len(r['fn'])}, FP {len(r['fp'])}"
            print(msg if a.mode == "own" and a.sep is not None else msg + f", outer-Se toward centre mean {np.mean(enc):+.2f} pm, {time.perf_counter() - t0:.1f} s")
    elif a.merge:
        merge(a)
    else:
        shard(a)
