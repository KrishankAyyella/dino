"""
exp13_error_estimator.py -- PLAN 2.4: a LEARNED estimator of "this crop will not be labelled correctly" (identifiability proxy)
==============================================================================================================================
True identifiability labels need the expert re-label (PLAN 3.1). Until then we train the estimator on the best available proxy -- whether the shipped probe
(models_clean_v2) classifies a LILA crop correctly (noisy: includes sequence-label noise) -- with features the deployed tool can compute WITHOUT labels:
crop quality (min side, luminance, contrast, saturation, dark fraction, Laplacian variance), detector confidence, relative box area, max-softmax,
entropy, margin, kNN similarity to the iNat training bank, Mahalanobis distance. Gradient boosting; 5-fold CAMERA-disjoint CV.
Compared with max-softmax alone and with the rule-based flags of pipeline/policy.py. Once expert labels exist, re-run with `--expert expert_labels.csv`
(target = expert 'not identifiable').
Outputs: experiments/exp13/results.json, experiments/exp13_error_estimator.png, pipeline/models_clean_v2/error_estimator.joblib
"""
import argparse
import glob
import sys
from pathlib import Path

import joblib
import numpy as np
from PIL import Image
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))
from common import *  # noqa
import policy

seed_all()
out = EXP / "exp13"
out.mkdir(exist_ok=True)
B = Bundle(ROOT / "pipeline/models_clean_v2/probe_dinov2_vits14.joblib")
classes = B.classes
E = lila_set("eval")
y = np.array([classes.index(n) for n in E["name"]])
loc = E["meta"]["location"].values
Xb, yb, _ = load08("../data/crops", "base")
itr = inat_split(yb)[0]
bank = Xb[itr]
n_ = lambda A: A / (np.linalg.norm(A, axis=1, keepdims=True) + 1e-9)
det = {}
for f in glob.glob(str(DATA / "detections/lila_eval_w*.jsonl")):
    for l in open(f):
        j = json.loads(l)
        det[j["file"].split("/")[-1]] = j
P = B.probs(E["X"])
S = B.std(E["X"])
srt = np.sort(P, 1)
feat = {"max_softmax": P.max(1), "margin": srt[:, -1] - srt[:, -2], "entropy": -(P * np.log(P + 1e-12)).sum(1),
        "knn_sim": np.sort(n_(E["X"]) @ n_(bank).T, axis=1)[:, -10], "maha": B.openset.distance(S)}
rows = []
for f, fn in zip(E["files"], E["meta"]["file"]):
    q = policy.crop_quality(Image.open(f).convert("RGB"))
    j = det[fn]
    an = [d for d in j["detections"] if d["category"] == "1" and d["conf"] >= 0.2]
    b = max(an, key=lambda d: d["conf"])
    rows.append([q["min_side_px"], q["mean_lum"], q["std_lum"], q["sat_frac"], q["dark_frac"], np.log1p(q["lap_var"]), b["conf"],
                 b["bbox"][2] * b["bbox"][3], len(an)])
Q = np.array(rows)
names = ["min_side_px", "mean_lum", "std_lum", "sat_frac", "dark_frac", "log_lap_var", "det_conf", "box_area", "n_boxes"] + list(feat)
X = np.c_[Q, np.stack(list(feat.values()), 1)]
wrong = (P.argmax(1) != y).astype(int)
target = wrong
ap = argparse.ArgumentParser()
ap.add_argument("--expert", default=None)
a = ap.parse_args()
if a.expert:
    raise SystemExit("--expert mode: map expert labels to crops as in exp11_expert_eval.py and set target = not identifiable (not implemented until labels exist)")
oof = np.zeros(len(y))
for tr, te in GroupKFold(5).split(X, wrong, loc):
    m = HistGradientBoostingClassifier(max_iter=150, learning_rate=0.06, max_depth=4, random_state=SEED).fit(X[tr], wrong[tr])
    oof[te] = m.predict_proba(X[te])[:, 1]
rule = np.array([len(policy.unidentifiable_reasons(dict(min_side_px=r[0], mean_lum=r[1], std_lum=r[2], sat_frac=r[3], dark_frac=r[4],
                                                       lap_var=np.expm1(r[5])), r[6])) for r in Q])
res = {"n": int(len(y)), "error_rate": float(wrong.mean()), "cv": "5-fold camera-disjoint",
       "auroc_predict_error": {"learned_estimator": float(roc_auc_score(wrong, oof)), "max_softmax_alone": float(roc_auc_score(wrong, -feat["max_softmax"])),
                               "knn_sim_alone": float(roc_auc_score(wrong, -feat["knn_sim"])), "rule_flags": float(roc_auc_score(wrong, rule))},
       "cluster_ci95_learned": cluster_bootstrap(lambda i: float(roc_auc_score(wrong[i], oof[i])) if 0 < wrong[i].sum() < len(i) else np.nan, loc, n_boot=200)}
# selective answering: review the k% highest estimated risk; accuracy of the rest
order = np.argsort(oof)
curve = []
for keep in (1.0, 0.9, 0.8, 0.7, 0.6, 0.5):
    idx = order[: int(len(order) * keep)]
    msp_idx = np.argsort(-feat["max_softmax"])[: int(len(order) * keep)]
    curve.append({"answered_share": keep, "acc_learned": float(1 - wrong[idx].mean()), "acc_msp": float(1 - wrong[msp_idx].mean())})
res["selective_accuracy"] = curve
m = HistGradientBoostingClassifier(max_iter=150, learning_rate=0.06, max_depth=4, random_state=SEED).fit(X, wrong)
joblib.dump({"model": m, "features": names, "target": "probe error on LILA crops (proxy for identifiability)", "trained_on": "LILA eval crops, models_clean_v2"},
            ROOT / "pipeline/models_clean_v2/error_estimator.joblib")
from sklearn.inspection import permutation_importance
pi = permutation_importance(m, X, wrong, n_repeats=3, random_state=SEED, scoring="roc_auc")
res["permutation_importance"] = dict(sorted(zip(names, map(float, pi.importances_mean)), key=lambda kv: -kv[1])[:8])
jdump(res, out / "results.json")
print(json.dumps(res, indent=1))
plt = plt_style()
fig, ax = plt.subplots(1, 2, figsize=(10, 4))
k = list(res["auroc_predict_error"])
v = [res["auroc_predict_error"][i] for i in k]
ax[0].bar(range(len(k)), v, color=[PAL["violet"], PAL["blue"], PAL["aqua"], PAL["ink2"]])
for i, x_ in enumerate(v):
    ax[0].text(i, x_ + 0.01, f"{x_:.3f}", ha="center", fontsize=8)
ax[0].set_xticks(range(len(k)), ["learned\nestimator", "max-softmax", "kNN sim", "rule flags"], fontsize=8)
ax[0].set_ylim(0.4, 0.9)
ax[0].set_title("AUROC for predicting a wrong label (camera-disjoint CV)")
c = res["selective_accuracy"]
ax[1].plot([100 * z["answered_share"] for z in c], [100 * z["acc_learned"] for z in c], marker="o", color=PAL["violet"], label="learned estimator")
ax[1].plot([100 * z["answered_share"] for z in c], [100 * z["acc_msp"] for z in c], marker="s", color=PAL["blue"], label="max-softmax")
ax[1].invert_xaxis()
ax[1].set_xlabel("share of crops answered (%)")
ax[1].set_ylabel("accuracy of answered (%)")
ax[1].legend(fontsize=8)
ax[1].set_title("Selective answering")
fig.tight_layout()
savefig(fig, "exp13_error_estimator.png")
