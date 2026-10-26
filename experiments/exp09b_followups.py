"""
exp09b_followups.py -- follow-ups to exp09 pilots: (a) self-training in the source feature space, (b) stacking the
label-free gains (sequence averaging, target re-standardisation + EM prior, site species list) on the camera-dense set,
(c) the same stack on held-out cameras of the sparse eval set with statistics from the other cameras only.
Outputs: experiments/exp09_pilots/followups.json
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from common import *  # noqa
import importlib.util
spec = importlib.util.spec_from_file_location("p9", Path(__file__).with_name("exp09_pilots.py"))
# re-use helpers without re-running pilots: copy the few we need
B = Bundle(EXP / "baseline/clean_mlp/probe_dinov2_vits14.joblib")
classes, C, m_ = B.classes, len(B.classes), B.base


def logits_std(S):
    h = np.maximum(S @ m_.coefs_[0] + m_.intercepts_[0], 0)
    z = h @ m_.coefs_[1] + m_.intercepts_[1]
    full = np.full((len(S), C), -30.0, np.float32)
    full[:, np.asarray(m_.classes_, int)] = z
    return full


def em_prior(P, prior_s, iters=200):
    pi = prior_s.copy()
    for _ in range(iters):
        Q = P * (pi / prior_s)
        Q /= Q.sum(1, keepdims=True)
        pi_new = Q.mean(0)
        if np.abs(pi_new - pi).max() < 1e-6:
            break
        pi = pi_new
    return Q


def sc(y, p, ms=20):
    return {"acc": round(float((p == y).mean()), 4), "macro_f1": round(macro_f1(y, p, ms), 4)}


seed_all()
Xb, yb, _ = load08("../data/crops", "base")
itr, ival, ite = inat_split(yb)
Xa = [load08("../data/crops", f"aug{i}")[0] for i in range(2)]
Xtr = np.concatenate([Xb[itr]] + [a[itr] for a in Xa]); ytr = np.tile(yb[itr], 3)
prior_s = np.bincount(ytr, minlength=C) / len(ytr)
R = {}

# (a) self-training, source scaler, pseudo-labels from one half of cameras, test on the other half
E = lila_set("eval"); yE = np.array([classes.index(n) for n in E["name"]]); locE = E["meta"]["location"].values
P = softmax(logits_std(B.std(E["X"])) / B.T)
rng = np.random.default_rng(SEED); ul = np.unique(locE); o = []
for rep in range(3):
    a = np.isin(locE, rng.permutation(ul)[: len(ul) // 2])
    sel = a & (P.max(1) >= 0.9)
    h = MLPHead(seed=rep).fit(np.r_[Xtr, E["X"][sel]], np.r_[ytr, P.argmax(1)[sel]], C)
    o.append(((P.argmax(1)[~a] == yE[~a]).mean(), (h.logits(E["X"][~a]).argmax(1) == yE[~a]).mean(),
              (P.argmax(1)[sel] == yE[sel]).mean(), sel.sum()))
o = np.array(o)
R["a_self_training_source_space"] = {"acc_before": float(o[:, 0].mean()), "acc_after": float(o[:, 1].mean()),
                                     "pseudo_label_precision": float(o[:, 2].mean()), "n_pseudo": float(o[:, 3].mean())}

# (b) stack on the dense set (transductive, label-free except the ORACLE species list)
D = lila_set("dense"); yD = np.array([classes.index(n) for n in D["name"]]); seq = D["meta"]["sequence"].values
X = D["X"]
def seqavg(P):
    df = pd.DataFrame(np.log(P + 1e-12)); df["s"] = seq
    Q = np.exp(df.groupby("s").mean().loc[seq].values); return Q / Q.sum(1, keepdims=True)
P0 = softmax(logits_std(B.std(X)) / B.T)
Pt = softmax(logits_std((X - X.mean(0)) / (X.std(0) + 1e-6)) / B.T)
Pem = em_prior(Pt, prior_s)
listm = np.zeros(C); listm[np.unique(yD)] = 1
st = {"0_baseline_frame": sc(yD, P0.argmax(1)),
      "1_+sequence_avg": sc(yD, seqavg(P0).argmax(1)),
      "2_+target_std+EM": sc(yD, seqavg(Pem).argmax(1)),
      "3_+ORACLE_species_list": sc(yD, seqavg(Pem * listm).argmax(1)),
      "seq+list_only": sc(yD, seqavg(P0 * listm).argmax(1))}
R["b_stack_dense"] = st

# (c) eval set, stats + EM from OTHER cameras only (realistic deployment with an unlabelled site sample)
o = []
for rep in range(10):
    a = np.isin(locE, rng.permutation(ul)[: len(ul) // 2])
    for f, t in ((a, ~a), (~a, a)):
        mu, sd = E["X"][f].mean(0), E["X"][f].std(0) + 1e-6
        Pf = softmax(logits_std((E["X"][f] - mu) / sd) / B.T)
        pi = em_prior(Pf, prior_s).mean(0)                          # prior estimated on other cameras
        Pt_ = softmax(logits_std((E["X"][t] - mu) / sd) / B.T) * (pi / prior_s)
        o.append(((P.argmax(1)[t] == yE[t]).mean(), (Pt_.argmax(1) == yE[t]).mean(),
                  macro_f1(yE[t], P.argmax(1)[t], 10), macro_f1(yE[t], Pt_.argmax(1), 10)))
o = np.array(o)
R["c_eval_target_std+EM_from_other_cameras"] = {"acc_before": float(o[:, 0].mean()), "acc_after": float(o[:, 1].mean()),
                                                "f1_before": float(o[:, 2].mean()), "f1_after": float(o[:, 3].mean())}
jdump(R, EXP / "exp09_pilots/followups.json")
print(json.dumps(R, indent=1))
