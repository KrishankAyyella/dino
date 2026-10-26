"""
exp03b_clean_background.py -- PLAN 2.7: background-only control WITHOUT a mask (real empty frames from the same cameras)
=====================================================================================================================
exp03 painted over the animal; the grey box leaked the animal's size (box geometry alone: 34-36 % on LILA). Here the inputs are genuinely EMPTY
frames (LILA label 'empty') from the cameras of the camera-dense set, labelled with the species that camera photographs (cameras showing a single
species only). Same frozen DINOv2 + MLP(256). Splits (5 seeds, 60/20/20): random frames vs camera-disjoint.
random: frames of a camera are on both sides (camera memorisation); camera-disjoint: habitat/scene cues only.
Chance = uniform and majority class on the same test fold.
Outputs: experiments/exp03b/results.json, experiments/exp03b_clean_background.png
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from common import *  # noqa

seed_all()
out = EXP / "exp03b"
out.mkdir(exist_ok=True)
base = DATA / "lila_dense_empty"
meta = pd.read_csv(base / "meta.csv")
files = [str(base / "raw" / r["class"] / r["file"]) for _, r in meta.iterrows()]
X = extract_features(files, "dense_empty", BACKBONE, "eval")
classes = sorted(meta["class"].unique())
y = np.array([classes.index(c) for c in meta["class"]])
seq, loc = meta["sequence"].values, meta["location"].values
res = {"n_frames": int(len(y)), "n_cameras": int(len(set(loc))), "classes": classes,
       "frames_per_class": {c: int((y == i).sum()) for i, c in enumerate(classes)}, "runs": []}
for kind in ("random", "camera"):
    for seed in range(5):
        tr, va, te = make_folds("random" if kind == "random" else "location", y, seq, loc, seed)
        h = MLPHead(seed=seed).fit(X[tr], y[tr], len(classes))
        p = h.logits(X[te]).argmax(1)
        vals, cnt = np.unique(y[tr], return_counts=True)
        res["runs"].append({"split": kind, "seed": seed, "n_test": int(len(te)), "acc": float((p == y[te]).mean()),
                            "macro_f1": macro_f1(y[te], p, 3), "uniform": 1 / len(vals),
                            "majority": float((y[te] == vals[cnt.argmax()]).mean()),
                            "test_cameras_seen_in_train": float(np.isin(loc[te], loc[tr]).mean())})
summ = {}
for kind in ("random", "camera"):
    rr = [r for r in res["runs"] if r["split"] == kind]
    summ[kind] = {m: {"mean": float(np.mean([r[m] for r in rr])), "sd": float(np.std([r[m] for r in rr], ddof=1))}
                  for m in ("acc", "macro_f1", "uniform", "majority", "test_cameras_seen_in_train")}
res["summary"] = summ
jdump(res, out / "results.json")
print(json.dumps(summ, indent=1))
plt = plt_style()
fig, ax = plt.subplots(figsize=(7, 4.2))
x = np.arange(2)
ax.bar(x - 0.2, [summ[k]["acc"]["mean"] for k in ("random", "camera")], 0.38, yerr=[summ[k]["acc"]["sd"] for k in ("random", "camera")],
       color=PAL["orange"], label="empty-frame background only", error_kw={"lw": 1, "capsize": 3})
ax.bar(x + 0.2, [summ[k]["majority"]["mean"] for k in ("random", "camera")], 0.38, color=PAL["grid"], label="majority-class chance")
for i, k in enumerate(("random", "camera")):
    ax.text(i - 0.2, summ[k]["acc"]["mean"] + 0.02, f"{summ[k]['acc']['mean']:.0%}", ha="center", fontsize=9)
ax.axhline(summ["random"]["uniform"]["mean"], color=PAL["ink2"], ls="--", lw=1)
ax.text(1.45, summ["random"]["uniform"]["mean"] + 0.01, "uniform chance", ha="right", fontsize=8)
ax.set_xticks(x, ["random frames\n(cameras shared)", "camera-disjoint"])
ax.set_ylim(0, 1)
ax.set_ylabel("accuracy (%d species)" % len(classes))
ax.set_title("Scene alone: no animal, no mask")
ax.legend(fontsize=8, loc="upper right")
fig.tight_layout()
savefig(fig, "exp03b_clean_background.png")
