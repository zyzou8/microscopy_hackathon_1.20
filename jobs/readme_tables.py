"""Rewrite the result sections of README_baseline.md from the (absolute-error) eval_summary.csv files."""
import sys, re
import numpy as np
sys.path.insert(0, "/scratch/ypz5502/hackathon_1.20")
import In2Se3_unet as M
D = M.DATASET_DEFAULT
def load(name, seed):
    return {(r["kind"], r["level"], r["item"]): r for r in M.read_csv(M.MODELS / name / f"seed{seed}" / "eval_summary.csv")}
RUNS = {"9:1 random split (2 seeds)": [load(D, 1), load(D, 2)],
        "5-fold CV (5 folds)": [load(f"{D}__fold{k}of5", 1) for k in range(5)],
        "50 nm holdout (2 seeds)": [load(f"{D}__hold50nm", s) for s in (1, 2)]}
def val(R, kind, level, item, col="mean_abs_pm"):
    return float(np.mean([float(r[(kind, level, item)][col]) for r in R]))
def cell(R, kind, level, item):
    return f"{val(R, kind, level, item):.2f} / {val(R, kind, level, item, 'std_abs_pm'):.2f}"
def table(head, rows):
    return "\n".join(["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(r) + " |" for r in rows])
out = ["## Results (absolute errors)",
       "All errors are **absolute values**: each cell is `mean |error| / std of |error|` in pm, averaged over the runs named in the heading. "
       "Direction (sign) is not distinguished. Detection rate 1.0000, false detections 0.0000 and class accuracy 1.0000 in every run, level and site.", ""]
for title, R in RUNS.items():
    levels = [l for l in M.IN_RANGE + M.THICK + ["all"] if ("loc_u", l, "L1") in R[0]]
    out.append(f"### {title}")
    for kind, lab in (("loc_u", "Localization, |error| along u (in-plane)"), ("loc_n", "Localization, |error| along n (c-axis)")):
        out += ["", lab, "", table(["level", "L1", "L2", "L3", "L4", "L5", "all"],
                [[l] + [cell(R, kind, l, f"L{k}") for k in M.LAYERS] + [cell(R, kind, l, "all")] for l in levels])]
    its = ["in-plane", "out-of-plane", "vdW"] + list(M.OOP_TYPES)
    out += ["", "Distance, |predicted - GT|", "", table(["level"] + its, [[l] + [cell(R, "dist", l, i) for i in its] for l in levels]),
            "", "Outer Se, |error along n|: " + ", ".join(f"{i} {cell(R, 'outerSe_toward_centre', 'all', i)}" for i in ("L1", "L5", "L1+L5")), ""]
p = M.PROJECT / "README_baseline.md"
s = p.read_text()
a, b = s.index("## Results"), s.index("## Known limitations")
s = s[:a] + "\n".join(out) + "\n" + s[b:]
c = s.find("## 5-fold cross-validation")
if c >= 0:
    e = s.index("## Leakage audit")
    s = s[:c] + ("## 5-fold cross-validation (8:2)\nStratified (thickness x group) 5-fold, each image in exactly one test fold; 10% of the other images used for early stopping; "
                 "seed 1 per fold (`jobs/cv.sh`, `--cv-summary`, per-fold values in `results/cv_summary.csv`). Tables are in the Results section above.\n\n") + s[e:]
s = re.sub(r'- The "outer Se pulled toward In" result.*\n', "- Errors are reported as absolute values, so they cannot show in which direction columns (for example outer Se) are displaced; the signed per-column errors remain in `eval_columns.csv`.\n", s)
s = s.replace("- Two seeds only; seed-to-seed differences are ~0.05 pm. CI is over images of one split.", "- Few seeds; CIs in `eval_summary.csv` are image-cluster bootstraps of the mean |error| for one split.")
p.write_text(s)
for t, R in RUNS.items():
    print(t, "| u", cell(R, "loc_u", "all", "all"), "| n", cell(R, "loc_n", "all", "all"), "| in", cell(R, "dist", "all", "in-plane"),
          "| oop", cell(R, "dist", "all", "out-of-plane"), "| vdW", cell(R, "dist", "all", "vdW"), "| outerSe", cell(R, "outerSe_toward_centre", "all", "L1+L5"))
    lv = [l for l in ("clean", "N100", "N316", "N1000") ]
    print("    by level u:", [cell(R, "loc_u", l, "all") for l in lv], "n:", [cell(R, "loc_n", l, "all") for l in lv])
h = RUNS["50 nm holdout (2 seeds)"]; c = RUNS["5-fold CV (5 folds)"]
print("T50 comparison  holdout u", cell(h, "loc_u", "T50", "all"), "cv", cell(c, "loc_u", "T50", "all"), " holdout n", cell(h, "loc_n", "T50", "all"), "cv", cell(c, "loc_n", "T50", "all"))
for i in ("in-plane", "out-of-plane", "vdW"):
    print("   dist", i, "holdout", cell(h, "dist", "T50", i), "cv", cell(c, "dist", "T50", i))
