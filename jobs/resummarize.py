"""Rebuild every eval_summary.csv from the saved per-column / per-pair CSVs with the current build_summary (no inference)."""
import sys, json, glob
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, "/scratch/ypz5502/hackathon_1.20")
import In2Se3_unet as M
meta = M.read_csv(M.PROJECT / "datasets_In2Se3" / M.DATASET_DEFAULT / "meta.csv")
grp = [[M.level_of(m), f"T{m['thickness_nominal_nm']}", "all"] for m in meta]
for f in sorted(glob.glob(str(M.MODELS / "*/seed*/eval_columns.csv"))):
    md = Path(f).parent
    c = pd.read_csv(md / "eval_columns.csv", keep_default_na=False, na_values=[""]).fillna({"site": "", "pred_site": "", "layer": 0})
    d = pd.read_csv(md / "eval_distances.csv")
    C = [dict(img=r.image_id, groups=grp[r.image_id], status=r.status, site=r.site, pred_site=r.pred_site, layer=int(r.layer),
              eu=r.err_u_pm, en=r.err_n_pm, enc=r.err_n_toward_centre_pm) for r in c.itertuples()]
    D = [dict(img=r.image_id, groups=grp[r.image_id], type=r.pair_type, sub=r.pair, status=r.status, err=r.err_pm) for r in d.itertuples()]
    imgs = [dict(groups=grp[i]) for i in json.load(open(md / "split.json"))["test"]]
    rows = M.build_summary(f"{md.parent.name}/{md.name}", C, D, imgs, True, np.random.default_rng(0))
    M.write_csv(md / "eval_summary.csv", M.SUMMARY_HEAD, rows)
    print("rebuilt", md.parent.name, md.name)
