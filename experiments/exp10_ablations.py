"""
exp10_ablations.py -- PLAN Phase 2 ablations (2.1 region data, 2.3 outlier exposure, 2.5 partial-view augmentation), one table
==========================================================================================================================
Same frozen DINOv2 ViT-S/14 + MLP(256) head, 3 seeds, all heads trained on cached features. Variants (train rows):
  base         old iNat train split: base + 2 augmented views (= the clean recipe)
  asia         Asia-only random-order iNat crops (data/crops_asia), per-class size matched to `base`, minus any photo in the old val/test
  base+asia    union
  base+partial base + 2 partial-view / degraded views (tf_partial)
  base+OE      base + 'other_animal' class from non-roster Asian mammals (data/crops_other)
  base+asia+partial  the two accepted-or-marginal changes together
  all          base + asia + partial + OE
Test sets (never trained on): LILA field crops (3,325; macro-F1 over classes with >=20), old iNat test split (1,616), iNat camera-trap-tagged crops
(data/crops_ct), and open-set: LILA known vs 975 LILA unknown crops (MSP over known classes; 'other' probability for OE; kNN k=10).
Paired cluster bootstrap by LILA camera (300 resamples) for the difference to `base`. Decision rule from PLAN.md G2: keep a change only if
LILA macro-F1 improves with a 95 % CI above 0 and in-domain accuracy drops by <= 1 pt.
Outputs: experiments/exp10/results.json, experiments/exp10_ablations.png
"""
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).parent))
from common import *  # noqa

seed_all()
out = EXP / "exp10"
out.mkdir(exist_ok=True)
SEEDS = (0, 1, 2)

# ---- features -------------------------------------------------------------------------
cls_o, files_o, yo = list_images(DATA / "crops")
classes = cls_o
C = len(classes)
Xo = load08("../data/crops", "base")[0]
Xo_aug = [load08("../data/crops", f"aug{i}")[0] for i in range(2)]
Xo_par = [extract_features(files_o, f"inat_old_partial{v}", BACKBONE, "partial", seed=100 + v) for v in (0, 1)]
itr, ival, ite = inat_split(yo)
stems_heldout = {Path(files_o[i]).stem for i in np.r_[ival, ite]}
cnt_old = np.bincount(yo[itr], minlength=C)


def crop_set(dirname, tag, n_aug=2):
    d = DATA / dirname
    if not d.exists():
        return None
    cl, fl, y = list_images(d)
    X = extract_features(fl, tag, BACKBONE, "eval")
    A = [extract_features(fl, tag + f"_aug{v}", BACKBONE, "aug", seed=200 + v) for v in range(n_aug)]
    return cl, fl, y, X, A


asia = crop_set("crops_asia", "inat_asia")
other = crop_set("crops_other", "inat_other", n_aug=1)
ct = None
if (DATA / "crops_ct").exists():
    cl, fl, y = list_images(DATA / "crops_ct")
    ct = (cl, fl, np.array([classes.index(cl[i]) for i in y]), extract_features(fl, "inat_ct", BACKBONE, "eval"))
E = lila_set("eval")
U = lila_set("unknown")
yE = np.array([classes.index(n) for n in E["name"]])
locE = E["meta"]["location"].values
rng = np.random.default_rng(SEED)

# ---- training sets ----------------------------------------------------------------------
def base_set():
    return (np.concatenate([Xo[itr]] + [a[itr] for a in Xo_aug]), np.tile(yo[itr], 3))


def asia_set():
    cl, fl, y0, X, A = asia
    y = np.array([classes.index(cl[i]) for i in y0])
    keep = np.array([Path(f).stem not in stems_heldout for f in fl])
    sel = []
    for c in range(C):
        idx = np.where((y == c) & keep)[0]
        sel.append(rng.choice(idx, size=min(len(idx), int(cnt_old[c])), replace=False) if len(idx) else idx)
    sel = np.concatenate(sel)
    return np.concatenate([X[sel]] + [a[sel] for a in A]), np.tile(y[sel], 1 + len(A)), len(sel)


def partial_set():
    return np.concatenate([p[itr] for p in Xo_par]), np.tile(yo[itr], 2)


def oe_set():
    cl, fl, y0, X, A = other
    return np.concatenate([X] + A), np.full(len(X) * (1 + len(A)), C)


VARIANTS = {"base": [base_set]}
if asia is not None:
    VARIANTS["asia"] = [asia_set]
    VARIANTS["base+asia"] = [base_set, asia_set]
VARIANTS["base+partial"] = [base_set, partial_set]
if other is not None:
    VARIANTS["base+OE"] = [base_set, oe_set]
if asia is not None:
    VARIANTS["base+asia+partial"] = [base_set, asia_set, partial_set]
if asia is not None and other is not None:
    VARIANTS["all"] = [base_set, asia_set, partial_set, oe_set]


def assemble(parts):
    X, Y = [], []
    n_extra = None
    for f in parts:
        r = f()
        X.append(r[0]); Y.append(r[1])
    return np.concatenate(X), np.concatenate(Y)


def knn_scores(bank, Q, k=10):
    n = lambda A: A / (np.linalg.norm(A, axis=1, keepdims=True) + 1e-9)
    return np.sort(n(Q) @ n(bank).T, axis=1)[:, -k]


res = {"seeds": list(SEEDS), "n_lila": int(len(yE)), "n_ct": int(len(ct[2])) if ct else 0, "variants": {}}
preds = {}
for name, parts in VARIANTS.items():
    Xt, Yt = assemble(parts)
    ncls = C + 1 if (Yt == C).any() else C
    rr = []
    P_E = []
    for s in SEEDS:
        h = MLPHead(seed=s).fit(Xt, Yt, ncls)
        pe = h.logits(E["X"]).argmax(1)
        P_E.append(pe)
        r = {"lila_acc": float((pe == yE).mean()), "lila_macro_f1": macro_f1(yE, pe, 20),
             "inat_test_acc": float((h.logits(Xo[ite]).argmax(1) == yo[ite]).mean())}
        if ct is not None:
            r["ct_acc"] = float((h.logits(ct[3]).argmax(1) == ct[2]).mean())
        lg_k, lg_u = h.logits(E["X"])[:, :C], h.logits(U["X"])[:, :C]
        msp = lambda lg: softmax(lg).max(1)
        r["unk_auroc_msp"] = float(roc_auc_score(np.r_[np.ones(len(lg_k)), np.zeros(len(lg_u))], np.r_[msp(lg_k), msp(lg_u)]))
        if ncls > C:
            pk, pu = softmax(h.logits(E["X"]))[:, C], softmax(h.logits(U["X"]))[:, C]
            r["unk_auroc_other_prob"] = float(roc_auc_score(np.r_[np.zeros(len(pk)), np.ones(len(pu))], np.r_[pk, pu]))
            r["unknown_predicted_other"] = float((h.logits(U["X"]).argmax(1) == C).mean())
            r["known_predicted_other"] = float((h.logits(E["X"]).argmax(1) == C).mean())
        r["unk_auroc_knn"] = float(roc_auc_score(np.r_[np.ones(len(E["X"])), np.zeros(len(U["X"]))],
                                                 np.r_[knn_scores(Xo[itr], E["X"]), knn_scores(Xo[itr], U["X"])]))
        rr.append(r)
    preds[name] = np.array(P_E)
    res["variants"][name] = {"n_train_rows": int(len(Yt)),
                             **{m: {"mean": float(np.mean([r[m] for r in rr])), "sd": float(np.std([r[m] for r in rr], ddof=1))}
                                for m in rr[0]}}
    print(name, {m: round(v["mean"], 3) for m, v in res["variants"][name].items() if isinstance(v, dict)}, flush=True)
    jdump(res, out / "results.json")

# ---- paired cluster bootstrap vs base -------------------------------------------------------
ul = np.unique(locE)
members = {g: np.where(locE == g)[0] for g in ul}
brng = np.random.default_rng(SEED)
boots = [np.concatenate([members[g] for g in brng.choice(ul, size=len(ul), replace=True)]) for _ in range(300)]
for name in VARIANTS:
    if name == "base":
        continue
    diffs_f1, diffs_acc = [], []
    for idx in boots:
        f_new = np.mean([macro_f1(yE[idx], p[idx], 20) for p in preds[name]])
        f_old = np.mean([macro_f1(yE[idx], p[idx], 20) for p in preds["base"]])
        diffs_f1.append(f_new - f_old)
        diffs_acc.append(np.mean([(p[idx] == yE[idx]).mean() for p in preds[name]]) - np.mean([(p[idx] == yE[idx]).mean() for p in preds["base"]]))
    v = res["variants"][name]
    v["diff_vs_base"] = {"lila_macro_f1": {"mean": float(np.mean(diffs_f1)), "ci95": [float(np.percentile(diffs_f1, 2.5)), float(np.percentile(diffs_f1, 97.5))]},
                         "lila_acc": {"mean": float(np.mean(diffs_acc)), "ci95": [float(np.percentile(diffs_acc, 2.5)), float(np.percentile(diffs_acc, 97.5))]},
                         "inat_test_acc_pts": 100 * (v["inat_test_acc"]["mean"] - res["variants"]["base"]["inat_test_acc"]["mean"])}
    v["keep_by_G2_rule"] = bool(v["diff_vs_base"]["lila_macro_f1"]["ci95"][0] > 0 and v["diff_vs_base"]["inat_test_acc_pts"] >= -1.0)
jdump(res, out / "results.json")

# ---- figure -------------------------------------------------------------------------------------
plt = plt_style()
names = list(VARIANTS)
fig, ax = plt.subplots(1, 3, figsize=(15, 4.4))
x = np.arange(len(names))
for j, (m, lab, c) in enumerate((("lila_macro_f1", "LILA field macro-F1", PAL["orange"]), ("inat_test_acc", "iNat test acc", PAL["blue"]),
                                 ("ct_acc", "iNat camera-trap-tagged acc", PAL["aqua"]))):
    if m not in res["variants"]["base"]:
        continue
    mu = [res["variants"][n][m]["mean"] for n in names]
    sd = [res["variants"][n][m]["sd"] for n in names]
    ax[0].bar(x + (j - 1) * 0.27, mu, 0.25, yerr=sd, color=c, label=lab, error_kw={"lw": 1, "capsize": 2})
ax[0].set_xticks(x, names, rotation=20, fontsize=8)
ax[0].set_ylim(0.4, 1.0)
ax[0].legend(fontsize=7.5, loc="lower left")
ax[0].set_title("Closed-set (3 seeds)")
d = [res["variants"][n].get("diff_vs_base", {}).get("lila_macro_f1", {"mean": 0, "ci95": [0, 0]}) for n in names]
ax[1].bar(x, [z["mean"] for z in d], 0.5, color=PAL["violet"], yerr=[[z["mean"] - z["ci95"][0] for z in d], [z["ci95"][1] - z["mean"] for z in d]],
          error_kw={"lw": 1, "capsize": 3})
ax[1].axhline(0, color=PAL["ink"], lw=0.8)
ax[1].set_xticks(x, names, rotation=20, fontsize=8)
ax[1].set_title("LILA macro-F1 vs base, 95 % camera-cluster CI")
mm = [("unk_auroc_msp", "MSP", PAL["blue"]), ("unk_auroc_knn", "kNN", PAL["aqua"]), ("unk_auroc_other_prob", "'other' prob", PAL["red"])]
for j, (m, lab, c) in enumerate(mm):
    vals = [res["variants"][n].get(m, {"mean": np.nan})["mean"] for n in names]
    ax[2].bar(x + (j - 1) * 0.27, vals, 0.25, color=c, label=lab)
ax[2].set_xticks(x, names, rotation=20, fontsize=8)
ax[2].set_ylim(0.5, 1.0)
ax[2].legend(fontsize=7.5)
ax[2].set_title("Unknown-species AUROC (LILA known vs unknown)")
fig.tight_layout()
savefig(fig, "exp10_ablations.png")
