"""
exp11_expert_eval.py -- score the expert re-labelling (PLAN 3.1) : true field accuracy, label noise, agreement, identifiability
=============================================================================================================================
Inputs
  --labels  expert_labels.csv  (id, species, identifiable, notes)        from data/relabel_package/index.html
  --key     data/relabel_package/KEY_do_not_share.csv                    id -> original LILA class, location, duplicate_of
Outputs: experiments/exp11_expert/results.json, experiments/exp11_expert.png
Reports (all with camera-cluster bootstrap CIs):
  * LILA sequence-label noise: share where the expert species != the original LILA label (among identifiable-to-species crops)
  * agreement on the repeated images (Cohen's kappa on species, % agreement on identifiable) -> human ceiling
  * probe accuracy against the EXPERT species on identifiable crops (the number to quote), and on all crops
  * identifiability: AUROC of the rule-based flag / of the probe's max-softmax and kNN distance for expert 'no_unidentifiable'
  * how many of the probe's 'errors' vs the original label are explained by label noise or unidentifiable crops
Self-test: python experiments/exp11_expert_eval.py --simulate   (builds a fake expert file from the key with 8 % label noise)
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))
from common import *  # noqa
import policy
from PIL import Image
from sklearn.metrics import roc_auc_score

ap = argparse.ArgumentParser()
ap.add_argument("--labels", default=None)
ap.add_argument("--key", default=str(DATA / "relabel_package/KEY_do_not_share.csv"))
ap.add_argument("--simulate", action="store_true")
a = ap.parse_args()
out = EXP / "exp11_expert"
out.mkdir(exist_ok=True)
key = pd.read_csv(key_path := a.key, dtype=str).fillna("")
if a.simulate:
    rng = np.random.default_rng(0)
    classes_all = sorted(json.loads((EXP / "taxonomy.json").read_text()))
    rows = []
    for _, r in key.iterrows():
        sp = r["orig_class"] if rng.random() > 0.08 else rng.choice(classes_all)
        idf = "no_unidentifiable" if rng.random() < 0.12 else "yes_species"
        rows.append({"id": r["id"], "species": "cannot_tell" if idf != "yes_species" else sp, "identifiable": idf, "notes": ""})
    lab = pd.DataFrame(rows)
else:
    lab = pd.read_csv(a.labels, dtype=str).fillna("")
df = key.merge(lab, on="id")
df = df[(df["species"] != "") & (df["identifiable"] != "")]
print(len(df), "labelled of", len(key))
ident = df["identifiable"] == "yes_species"
df["expert_species"] = np.where(ident, df["species"], "")

# ---- agreement on duplicates --------------------------------------------------------------------
dup = df[df["duplicate_of"] != ""].merge(df[["id", "species", "identifiable"]], left_on="duplicate_of", right_on="id", suffixes=("", "_first"))
agree = {}
if len(dup):
    from sklearn.metrics import cohen_kappa_score
    agree = {"n_pairs": int(len(dup)), "species_agreement": float((dup["species"] == dup["species_first"]).mean()),
             "identifiable_agreement": float((dup["identifiable"] == dup["identifiable_first"]).mean()),
             "kappa_species": float(cohen_kappa_score(dup["species"], dup["species_first"]))}
res = {"n_labelled": int(len(df)), "n_identifiable_species": int(ident.sum()), "duplicates": agree,
       "share_unidentifiable": float((df["identifiable"] == "no_unidentifiable").mean()),
       "share_family_only": float((df["identifiable"] == "yes_genus_or_family_only").mean())}

# ---- original-label noise + probe vs expert ---------------------------------------------------------
orig = df["orig_class"].values
exp_sp = df["expert_species"].values
sub = ident.values
res["lila_label_noise_among_identifiable"] = float((exp_sp[sub] != orig[sub]).mean()) if sub.any() else None
B = Bundle(EXP / "baseline/clean_mlp/probe_dinov2_vits14.joblib")
L = lila_set("eval")
meta = L["meta"].copy()
meta["path"] = L["files"]
# map package images back to LILA crops through (class, location, sequence)
idx = {}
for i, r in meta.iterrows():
    idx.setdefault((r["class"], r["location"], str(r["sequence"])), []).append(i)
rows = []
for _, r in df.iterrows():
    k = (r["orig_class"], r["location"], str(r["sequence"]))
    rows.append(idx[k][0] if k in idx else -1)
df["row"] = rows
df = df[df["row"] >= 0].reset_index(drop=True)
ident = (df["identifiable"] == "yes_species").values
X = L["X"][df["row"].values]
P = B.probs(X)
pred = np.array([B.classes[k] for k in P.argmax(1)])
mx = P.max(1)
cam = df["location"].values
y_orig = df["orig_class"].values
y_exp = df["expert_species"].values
res["probe_vs_original_label_acc"] = float((pred == y_orig).mean())
res["probe_vs_expert_acc_identifiable"] = float((pred[ident] == y_exp[ident]).mean()) if ident.any() else None
res["probe_vs_expert_acc_identifiable_ci95_by_camera"] = (cluster_bootstrap(
    lambda i: float((pred[i][ident[i]] == y_exp[i][ident[i]]).mean()) if ident[i].any() else np.nan, cam, n_boot=500) if ident.any() else None)
wrong = pred != y_orig
res["of_probe_errors_vs_original"] = {
    "n_errors": int(wrong.sum()),
    "unidentifiable_crop": float((wrong & ~ident).sum() / max(1, wrong.sum())),
    "expert_agrees_with_probe_so_label_wrong": float((wrong & ident & (pred == y_exp)).sum() / max(1, wrong.sum())),
    "genuine_model_error": float((wrong & ident & (pred != y_exp)).sum() / max(1, wrong.sum()))}

# ---- identifiability: rule-based + confidence + kNN ---------------------------------------------------------
reasons = []
for f in df["row"].values:
    q = policy.crop_quality(Image.open(L["files"][f]).convert("RGB"))
    reasons.append(len(policy.unidentifiable_reasons(q)))
Xb = load08("../data/crops", "base")[0]
itr = inat_split(load08("../data/crops", "base")[1])[0]
n = lambda A: A / (np.linalg.norm(A, axis=1, keepdims=True) + 1e-9)
knn = np.sort(n(X) @ n(Xb[itr]).T, axis=1)[:, -10]
y01 = (~ident).astype(int)
if 0 < y01.sum() < len(y01):
    res["identifiability_auroc"] = {"rule_flags": float(roc_auc_score(y01, np.array(reasons))),
                                    "max_softmax": float(roc_auc_score(y01, -mx)), "knn_similarity": float(roc_auc_score(y01, -knn))}
    flagged = np.array(reasons) > 0
    res["rule_flag"] = {"flagged": int(flagged.sum()), "precision_unidentifiable": float((flagged & ~ident).sum() / max(1, flagged.sum())),
                        "recall_unidentifiable": float((flagged & ~ident).sum() / max(1, (~ident).sum()))}
jdump(res, out / ("results_SIMULATED_selftest.json" if a.simulate else "results.json"))
print(json.dumps(res, indent=1))

plt = plt_style()
fig, ax = plt.subplots(1, 2, figsize=(10, 4))
e = res["of_probe_errors_vs_original"]
vals = [e["unidentifiable_crop"], e["expert_agrees_with_probe_so_label_wrong"], e["genuine_model_error"]]
ax[0].barh(range(3), vals, color=[PAL["ink2"], PAL["violet"], PAL["red"]])
ax[0].set_yticks(range(3), ["unidentifiable crop", "label wrong (expert = probe)", "genuine model error"])
for i, v in enumerate(vals):
    ax[0].text(v + 0.01, i, f"{v:.0%}", va="center")
ax[0].set_xlim(0, 1)
ax[0].invert_yaxis()
ax[0].set_title(f"What the probe's {e['n_errors']} 'errors' are (expert-based)")
acc = [res["probe_vs_original_label_acc"], res["probe_vs_expert_acc_identifiable"] or 0]
ax[1].bar(range(2), acc, color=[PAL["orange"], PAL["blue"]])
for i, v in enumerate(acc):
    ax[1].text(i, v + 0.01, f"{v:.1%}", ha="center")
ax[1].set_xticks(range(2), ["vs original LILA label\n(all crops)", "vs expert species\n(identifiable crops)"])
ax[1].set_ylim(0, 1)
ax[1].set_title("Field accuracy: noisy labels vs expert labels")
fig.tight_layout()
savefig(fig, "exp11_expert.png" if not a.simulate else "exp11_expert_SIMULATED.png")
