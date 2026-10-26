"""
exp04_open_set.py -- Experiment 4: does the classifier know when it doesn't know?
=================================================================================
Detectors (all on the frozen DINOv2 ViT-S/14 + MLP(256) probe trained on iNaturalist crops only):
  msp     max-softmax probability (Hendrycks & Gimpel)               [T=1 and T=T_val]
  energy  T * logsumexp(logits / T) (Liu et al.)                      [T=1 and T=T_val]
  maha    Mahalanobis distance to the nearest class mean, tied Ledoit-Wolf covariance, on the
          standardised features (the repo's heads.OpenSetDetector, refit on the clean train rows)
  knn     cosine similarity to the k-th nearest iNaturalist train feature (k=10; k sweep in json)

Known vs unknown:
  S1 (primary, same domain)   known = LILA frames of the 32-roster species,
                              unknown = LILA frames of 50 non-roster taxa from the same SWG cameras
                              (near: relatives of roster families, e.g. other muntjacs/macaques/porcupines;
                              far: rodents, tree-shrew, ...; birds)
  S2 (domain-confounded)      known = iNaturalist test crops, unknown = the same LILA unknowns
  S3 (errors)                 correct vs wrong among LILA known frames (selective prediction)
Metrics: AUROC (known = positive), FPR@95TPR (share of unknowns accepted when 95% of knowns are),
ECE (15 bins) before / after temperature scaling, with T from iNat val and re-fit on held-out
LILA cameras.
Outputs: experiments/exp04_open_set/results.json, experiments/exp04_open_set.png
"""
import sys
from pathlib import Path

import numpy as np
from scipy.special import logsumexp
from sklearn.metrics import roc_auc_score, roc_curve

sys.path.insert(0, str(Path(__file__).parent))
from common import *  # noqa
from heads import OpenSetDetector, expected_calibration_error, fit_temperature

seed_all()
out = EXP / "exp04_open_set"
out.mkdir(exist_ok=True)
BUNDLE = EXP / "baseline/clean_mlp/probe_dinov2_vits14.joblib"
B = Bundle(BUNDLE)
classes = B.classes
tax = load_taxonomy()
roster_fam = {v["family"].lower() for v in tax.values()}
roster_gen = {v["genus"].lower() for v in tax.values()}

# ---- data -------------------------------------------------------------------
Xb, yb, _ = load08("../data/crops", "base")
itr, ival, ite = inat_split(yb)
Xtr = np.concatenate([load08("../data/crops", t)[0][itr] for t in ("base", "aug0", "aug1")])
ytr = np.tile(yb[itr], 3)
K, U = lila_set("eval"), lila_set("unknown")
yK = np.array([classes.index(n) for n in K["name"]])
um = U["meta"]
BIRD = {"galliformes", "passeriformes", "columbiformes", "accipitriformes", "strigiformes",
        "piciformes", "charadriiformes", "bucerotiformes", "pelecaniformes", "trogoniformes"}
is_bird = um["order"].str.lower().isin(BIRD).values
near = (um["family"].str.lower().isin(roster_fam)).values & ~is_bird
grp = np.where(is_bird, "birds", np.where(near, "mammals: same family as a roster species",
                                         "mammals: other families"))

# ---- scorers ----------------------------------------------------------------
Str = B.std(Xtr)
osd = OpenSetDetector(percentile=99).fit(Str, ytr)
Xn = lambda A: A / (np.linalg.norm(A, axis=1, keepdims=True) + 1e-9)
bank = Xn(Xb[itr])


def knn_score(X, k):
    sims = Xn(X) @ bank.T
    return np.sort(sims, axis=1)[:, -k]


def scores(X, k=10):
    lg = B.logits(X)
    T = B.T
    return {
        "msp (T=1)": softmax(lg).max(1),
        f"msp (T={T:.1f})": softmax(lg / T).max(1),
        "energy (T=1)": logsumexp(lg, axis=1),
        f"energy (T={T:.1f})": T * logsumexp(lg / T, axis=1),
        "mahalanobis": -osd.distance(B.std(X)),
        f"knn (k={k})": knn_score(X, k),
    }


def fpr95(s_known, s_unk):
    thr = np.percentile(s_known, 5)           # accept 95% of knowns
    return float((s_unk >= thr).mean())


def auroc(s_known, s_unk):
    y = np.r_[np.ones(len(s_known)), np.zeros(len(s_unk))]
    return float(roc_auc_score(y, np.r_[s_known, s_unk]))


sK, sU, sI = scores(K["X"]), scores(U["X"]), scores(Xb[ite])
names = list(sK)
res = {"setup": {"probe": str(BUNDLE.relative_to(ROOT)), "T_val": B.T, "n_known_lila": int(len(yK)),
                 "n_unknown_lila": int(len(um)), "n_unknown_species": int(um["class"].nunique()),
                 "n_known_inat_test": int(len(ite)), "unknown_groups": {g: int((grp == g).sum())
                                                                         for g in np.unique(grp)}}}
loc_k = K["meta"]["location"].values
S = {}
for sname, sk in (("S1_lila_known_vs_lila_unknown", sK), ("S2_inat_test_vs_lila_unknown", sI)):
    S[sname] = {}
    for n in names:
        ci = None
        if sname.startswith("S1"):
            su = sU[n]
            ci = cluster_bootstrap(
                lambda i, n=n, su=su: auroc(sk[n][i], su), loc_k, n_boot=200)
        S[sname][n] = {"auroc": auroc(sk[n], sU[n]), "fpr@95tpr": fpr95(sk[n], sU[n]),
                       **({"auroc_ci95_by_location": ci} if ci else {})}
# per-group breakdown on S1
S["S1_by_unknown_group"] = {}
for g in np.unique(grp):
    m = grp == g
    S["S1_by_unknown_group"][g] = {n: {"auroc": auroc(sK[n], sU[n][m]),
                                       "fpr@95tpr": fpr95(sK[n], sU[n][m])} for n in names}
# S3: wrong-vs-right among known LILA frames
pred = B.logits(K["X"]).argmax(1)
right = (pred == yK)
S["S3_misclassification_detection"] = {
    n: {"auroc": float(roc_auc_score(right, sK[n])),
        "fpr@95tpr": float((sK[n][~right] >= np.percentile(sK[n][right], 5)).mean())}
    for n in names}
S["S3_misclassification_detection"]["_lila_error_rate"] = float((~right).mean())
# k sweep
S["knn_k_sweep_S1_auroc"] = {str(k): auroc(knn_score(K["X"], k), knn_score(U["X"], k))
                             for k in (1, 5, 10, 20, 50)}
res["detection"] = S

# ---- calibration --------------------------------------------------------------
def ece_nll_brier(lg, y, T):
    p = softmax(lg / T)
    return {"ece": expected_calibration_error(p, y),
            "nll": float(-np.log(np.clip(p[np.arange(len(y)), y], 1e-12, None)).mean()),
            "brier": float(((p - np.eye(p.shape[1])[y]) ** 2).sum(1).mean()),
            "acc": float((p.argmax(1) == y).mean())}


lgI, lgK = B.logits(Xb[ite]), B.logits(K["X"])
cal = {"T_from_inat_val": B.T}
cal["inat_test"] = {"before_T=1": ece_nll_brier(lgI, yb[ite], 1.0),
                    "after_T_val": ece_nll_brier(lgI, yb[ite], B.T)}
cal["lila_known"] = {"before_T=1": ece_nll_brier(lgK, yK, 1.0),
                     "after_T_val(inat)": ece_nll_brier(lgK, yK, B.T)}
# re-fit T on half of the LILA cameras, test on the other half (and swap)
rng = np.random.default_rng(SEED)
ul = np.unique(loc_k)
rs = []
for rep in range(20):
    perm = rng.permutation(ul)
    a = np.isin(loc_k, perm[: len(ul) // 2])
    for fit, tst in ((a, ~a), (~a, a)):
        T_ = fit_temperature(lgK[fit], yK[fit])[0]
        rs.append((T_, ece_nll_brier(lgK[tst], yK[tst], T_)["ece"],
                   ece_nll_brier(lgK[tst], yK[tst], B.T)["ece"],
                   ece_nll_brier(lgK[tst], yK[tst], 1.0)["ece"]))
rs = np.array(rs)
cal["lila_known"]["after_T_refit_on_other_cameras"] = {
    "T_mean": float(rs[:, 0].mean()), "T_sd": float(rs[:, 0].std()),
    "ece_mean": float(rs[:, 1].mean()), "ece_sd": float(rs[:, 1].std()),
    "ece_with_T_val_same_halves": float(rs[:, 2].mean()), "ece_T1_same_halves": float(rs[:, 3].mean())}
res["calibration"] = cal
jdump(res, out / "results.json")

# ---- figure -----------------------------------------------------------------
plt = plt_style()
fig, ax = plt.subplots(1, 3, figsize=(15, 4.3))
cols = [PAL["blue"], PAL["orange"], PAL["aqua"], PAL["violet"]]
pick = ["msp (T=1)", f"energy (T=1)", "mahalanobis", "knn (k=10)"]
for n, c in zip(pick, cols):
    fpr, tpr, _ = roc_curve(np.r_[np.ones(len(sK[n])), np.zeros(len(sU[n]))],
                            np.r_[sK[n], sU[n]])
    ax[0].plot(fpr, tpr, color=c, label=f"{n.split(' ')[0]}  AUROC {S['S1_lila_known_vs_lila_unknown'][n]['auroc']:.3f}")
ax[0].plot([0, 1], [0, 1], color=PAL["ink2"], ls=":", lw=1)
ax[0].axhline(0.95, color=PAL["grid"], lw=0.8)
ax[0].set_xlabel("false-positive rate (unknown accepted)")
ax[0].set_ylabel("true-positive rate (known accepted)")
ax[0].set_title("S1: LILA known vs LILA unknown")
ax[0].legend(fontsize=8, loc="lower right")
# per-group AUROC
gnames = list(S["S1_by_unknown_group"])
w = 0.2
for j, (n, c) in enumerate(zip(pick, cols)):
    v = [S["S1_by_unknown_group"][g][n]["auroc"] for g in gnames]
    ax[1].bar(np.arange(len(gnames)) + (j - 1.5) * w, v, w, color=c, label=n.split(" ")[0])
ax[1].set_xticks(range(len(gnames)), [g.replace("mammals: ", "mammals:\n") for g in gnames], fontsize=7.5)
ax[1].set_ylim(0.4, 1.0)
ax[1].set_ylabel("AUROC")
ax[1].set_title("By kind of unknown")
ax[1].legend(fontsize=7.5, ncol=2)


def rel(lg, y, T):
    p = softmax(lg / T)
    conf, ok = p.max(1), (p.argmax(1) == y).astype(float)
    edges = np.linspace(0, 1, 11)
    xs, ys = [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.sum() >= 10:
            xs.append(conf[m].mean())
            ys.append(ok[m].mean())
    return xs, ys


ax[2].plot([0, 1], [0, 1], color=PAL["ink2"], ls=":", lw=1)
for lab, lg, y_, T_, c, ls in (
        ("iNat test, T=1", lgI, yb[ite], 1.0, PAL["blue"], "--"),
        (f"iNat test, T={B.T:.1f}", lgI, yb[ite], B.T, PAL["blue"], "-"),
        ("LILA, T=1", lgK, yK, 1.0, PAL["orange"], "--"),
        (f"LILA, T={B.T:.1f} (from iNat)", lgK, yK, B.T, PAL["orange"], "-")):
    xs, ys = rel(lg, y_, T_)
    ece = ece_nll_brier(lg, y_, T_)["ece"]
    ax[2].plot(xs, ys, color=c, ls=ls, marker="o", ms=4, label=f"{lab}  ECE {ece:.3f}")
ax[2].set_xlabel("confidence")
ax[2].set_ylabel("accuracy")
ax[2].set_title("Reliability before / after temperature scaling")
ax[2].legend(fontsize=7.5, loc="upper left")
fig.tight_layout()
savefig(fig, "exp04_open_set.png")
print(json.dumps({k: v for k, v in res["detection"]["S1_lila_known_vs_lila_unknown"].items()}, indent=1))
print(json.dumps(res["calibration"], indent=1))
