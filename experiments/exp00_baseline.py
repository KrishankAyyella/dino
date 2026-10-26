"""
exp00_baseline.py -- baseline reproduction + leakage audit of the 92.3% reference
=================================================================================
Reference (pipeline/models_advanced/metrics_dinov2_vits14.json, read-only): 92.34% acc, 0.9214 macro-F1,
trained with  08_train_advanced.py --data crops --extra-data crops_night lila_real --aug-views 2 --tta --head all.

1. Reproduction: the same command on freshly rebuilt data (experiments/baseline/reference_config).
2. Leakage audit with cached features. 07_augment_night.py converts EVERY crop (fraction=1.0) and 08 merges
   the whole folder into training, so the infrared twin of each *test* crop is a training image;
   lila_real adds field frames to training (so evaluating that model on LILA would also be leaky).
   Variants (3 seeds, MLP(256), test = iNat test crops with flip TTA, same split as 08):
     clean            base + 2 aug views (train rows only)
     +night(train)    plus IR twins of TRAIN crops only            (legitimate use of 07)
     +night(all)      plus IR twins of all crops incl. test ones   (the reference recipe's leak)
     +night(all)+lila plus lila_real                                (the full reference recipe)
Outputs: experiments/exp00_baseline/results.json, experiments/exp00_baseline.png
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from common import *  # noqa

seed_all()
out = EXP / "exp00_baseline"
out.mkdir(exist_ok=True)
ref = json.loads((ROOT / "pipeline/models_advanced/metrics_dinov2_vits14.json").read_text())
rep = json.loads((EXP / "baseline/reference_config/metrics_dinov2_vits14.json").read_text())
cln = json.loads((EXP / "baseline/clean_mlp/metrics_dinov2_vits14.json").read_text())

Xb, y, classes = load08("../data/crops", "base")
Xf = load08("../data/crops", "flip")[0]
Xa = [load08("../data/crops", f"aug{i}")[0] for i in range(2)]
Xn, yn, cn = load08("../data/crops_night", "extra_crops_night")
assert (yn == y).all() and cn == classes, "night twins must align with crops"
Xl, yl, _ = load08("../data/lila_real", "extra_lila_real")
itr, ival, ite = inat_split(y)
Xte = (Xb[ite] + Xf[ite]) / 2


def train_set(variant):
    X = [Xb[itr]] + [a[itr] for a in Xa]
    Y = [y[itr]] * 3
    if variant in ("night_train",):
        X.append(Xn[itr]); Y.append(y[itr])
    if variant in ("night_all", "night_all_lila"):
        X.append(Xn); Y.append(y)
    if variant == "night_all_lila":
        X.append(Xl); Y.append(yl)
    return np.concatenate(X), np.concatenate(Y)


res = {"reference_published": {"acc": ref["test_accuracy"], "macro_f1": ref["test_macro_f1"],
                               "n_test": ref["n_test"], "n_train": ref["n_train"], "head": ref["head"]},
       "reproduction_08_reference_config": {"acc": rep["test_accuracy"], "macro_f1": rep["test_macro_f1"],
                                            "n_test": rep["n_test"], "n_train": rep["n_train"], "head": rep["head"],
                                            "ece_before": rep["ece_before"], "ece_after": rep["ece_after"]},
       "clean_08_mlp_no_extra_data": {"acc": cln["test_accuracy"], "macro_f1": cln["test_macro_f1"],
                                      "n_test": cln["n_test"], "n_train": cln["n_train"],
                                      "ece_before": cln["ece_before"], "ece_after": cln["ece_after"]},
       "n_crops": int(len(y)), "n_classes": len(classes), "audit": {}}
for v in ("clean", "night_train", "night_all", "night_all_lila"):
    Xtr, ytr = train_set(v)
    rr = []
    for s in range(3):
        h = MLPHead(seed=s).fit(Xtr, ytr, len(classes))
        p = h.logits(Xte).argmax(1)
        rr.append((float((p == y[ite]).mean()), macro_f1(y[ite], p)))
    rr = np.array(rr)
    res["audit"][v] = {"n_train": int(len(ytr)), "acc_mean": float(rr[:, 0].mean()), "acc_sd": float(rr[:, 0].std(ddof=1)),
                       "macro_f1_mean": float(rr[:, 1].mean()), "macro_f1_sd": float(rr[:, 1].std(ddof=1))}
    print(v, res["audit"][v], flush=True)
res["audit"]["leak_effect_macro_f1_night_all_minus_night_train"] = (
    res["audit"]["night_all"]["macro_f1_mean"] - res["audit"]["night_train"]["macro_f1_mean"])
res["audit"]["leak_effect_macro_f1_reference_recipe_minus_clean"] = (
    res["audit"]["night_all_lila"]["macro_f1_mean"] - res["audit"]["clean"]["macro_f1_mean"])
res["notes"] = ["Reproduction lands +1.5 pt ABOVE the published figure (data re-downloaded: 10,772 crops vs ~11.2k; "
                "iNaturalist ordering and MegaDetector 640px differ). Direction is consistent with the leak below.",
                "All later experiments use the clean probe (experiments/baseline/clean_mlp), never the reference recipe."]
jdump(res, out / "results.json")

plt = plt_style()
fig, ax = plt.subplots(figsize=(8, 4))
names = ["published\nreference", "reproduced\nreference recipe", "audit:\nclean", "audit:\n+night (train only)",
         "audit:\n+night (all, leaky)", "audit:\n+night(all)+LILA"]
v = [ref["test_macro_f1"], rep["test_macro_f1"]] + [res["audit"][k]["macro_f1_mean"]
                                                    for k in ("clean", "night_train", "night_all", "night_all_lila")]
cols = [PAL["ink2"], PAL["ink2"], PAL["blue"], PAL["blue"], PAL["orange"], PAL["orange"]]
ax.bar(range(6), v, color=cols)
for i, x in enumerate(v):
    ax.text(i, x + 0.004, f"{x:.3f}", ha="center", fontsize=8)
ax.set_ylim(0.88, 0.96)
ax.set_xticks(range(6), names, fontsize=7.5)
ax.set_ylabel("iNaturalist test macro-F1")
ax.set_title("Reference recipe vs leak-free variants (orange = test crops' IR twins in training)")
fig.tight_layout()
savefig(fig, "exp00_baseline.png")
