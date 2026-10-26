"""
exp05b_better_abstention.py -- PLAN 2.8: stronger abstention policies, scored on site-shifted data
=================================================================================================
exp05: conformal LAC set + lowest-common-ancestor (LCA) fallback beat a flat softmax threshold (97.7 % vs 89.6 % answered accuracy at 35 % vs 33 %
review) but over-covers (0.985 vs 0.90 target) and its guarantee fails when calibrated off-site. Here (calibration = other LILA cameras, 40 random
camera splits, alpha 0.10 and 0.20; temperature re-fitted on the calibration cameras):
  flat            top-1 above a threshold chosen for answered accuracy >= 1-alpha
  lac_lca         exp05 baseline
  aps_lca         APS non-conformity (cumulative sorted mass until the truth is included) + LCA fallback
  mondrian_cls    LAC calibrated separately per predicted class (class-conditional coverage), + LCA
  mondrian_dn     LAC calibrated separately for day and night frames, + LCA
  cost            decision-theoretic: choose the tree node (species/genus/family/order) or 'review' minimising expected cost
                  w*(1-mass) + info(level), review cost 1; w swept over {1.5,2,3,4,6,10,20}  (no coverage guarantee)
Scored with: review rate, accuracy of answered nodes, species-level share, and per-class worst-case answered accuracy (Mondrian's point).
Outputs: experiments/exp05b/results.json, experiments/exp05b_better_abstention.png
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from common import *  # noqa
from heads import fit_temperature

seed_all()
out = EXP / "exp05b"
out.mkdir(exist_ok=True)
B = Bundle(EXP / "baseline/clean_mlp/probe_dinov2_vits14.joblib")
classes = B.classes
tax = load_taxonomy()
LEVELS = ["species", "genus", "family", "order", "root"]
lvl_id = np.zeros((5, len(classes)), int)
ids = [dict() for _ in range(5)]
for j, c in enumerate(classes):
    for l, nme in enumerate([c, tax[c]["genus"], tax[c]["family"], tax[c]["order"], "ROOT"]):
        lvl_id[l, j] = ids[l].setdefault(nme, len(ids[l]))
onehot = [np.eye(lvl_id[l].max() + 1)[lvl_id[l]] for l in range(5)]
INFO = np.array([0.0, 0.15, 0.35, 0.6])           # informativeness cost of answering at species/genus/family/order

E = lila_set("eval")
y = np.array([classes.index(n) for n in E["name"]])
loc = E["meta"]["location"].values
dt = pd.to_datetime(E["meta"]["datetime"], errors="coerce", format="mixed")
h = dt.dt.hour.values.astype(float)
night = np.where(np.isnan(h), 0, ((h < 6) | (h >= 18)).astype(int))
LG = B.logits(E["X"])


def q_hat(sc, alpha):
    n = len(sc)
    k = int(np.ceil((n + 1) * (1 - alpha)))
    return np.inf if k > n or n == 0 else float(np.sort(sc)[k - 1])


def lca(S):
    level = np.full(len(S), 4)
    node = np.zeros(len(S), int)
    for l in (3, 2, 1, 0):
        cnt = S.astype(float) @ onehot[l]
        single = (cnt > 0).sum(1) == 1
        level[single] = l
        node[single] = cnt[single].argmax(1)
    return level, node


def evaluate(level, node, yt):
    ans = level < 4
    ok = np.array([a and lvl_id[l][t] == n for a, l, n, t in zip(ans, level, node, yt)])
    return {"review": float((~ans).mean()), "answered_acc": float(ok[ans].mean()) if ans.any() else float("nan"),
            "species_share": float((level == 0).mean()), "covered_incl_root": float((ok | ~ans).mean())}


def per_class_worst(level, node, yt, min_n=15):
    ans = level < 4
    ok = np.array([a and lvl_id[l][t] == n for a, l, n, t in zip(ans, level, node, yt)])
    accs = [ok[(yt == c) & ans].mean() for c in np.unique(yt) if ((yt == c) & ans).sum() >= min_n]
    return float(np.min(accs)) if accs else float("nan")


def sets_lac(P, q):
    S = (1 - P) <= q
    S[np.arange(len(P)), P.argmax(1)] = True
    return S


def sets_aps(P, q):
    order = np.argsort(-P, 1)
    cs = np.cumsum(np.take_along_axis(P, order, 1), 1)
    keep = (cs - np.take_along_axis(P, order, 1)) <= q       # include classes until cumulative mass passes q
    S = np.zeros_like(P, bool)
    np.put_along_axis(S, order, keep, 1)
    S[np.arange(len(P)), P.argmax(1)] = True
    return S


def aps_score(P, yt):
    order = np.argsort(-P, 1)
    ps = np.take_along_axis(P, order, 1)
    cs = np.cumsum(ps, 1) - ps
    rank = np.argmax(order == yt[:, None], 1)
    return cs[np.arange(len(P)), rank]


def chain_nodes(P):
    top = P.argmax(1)
    M = np.stack([(P @ onehot[l])[np.arange(len(P)), lvl_id[l][top]] for l in range(4)], 1)
    return M, top


def cost_rule(P, w, review_cost=1.0):
    M, top = chain_nodes(P)
    exp_cost = (1 - M) * w + INFO[None, :]                # (n, 4)
    best = exp_cost.argmin(1)
    best_cost = exp_cost[np.arange(len(P)), best]
    level = np.where(best_cost < review_cost, best, 4)
    node = np.array([lvl_id[l][t] if l < 4 else 0 for l, t in zip(level, top)])
    return level, node


def run_split(cal, te, alpha):
    T = fit_temperature(LG[cal], y[cal])[0]
    Pc, Pt = softmax(LG[cal] / T), softmax(LG[te] / T)
    yc, yt = y[cal], y[te]
    r = {}
    # flat
    conf, ok = Pc.max(1), Pc.argmax(1) == yc
    thr = 1.0 + 1e-9
    for t in np.unique(np.r_[conf, 1.0]):
        a = conf >= t
        if a.sum() and ok[a].mean() >= 1 - alpha:
            thr = min(thr, t)
    ans = Pt.max(1) >= thr
    lv, nd = np.where(ans, 0, 4), np.where(ans, Pt.argmax(1), 0)
    r["flat"] = (evaluate(lv, nd, yt), per_class_worst(lv, nd, yt))
    # lac + lca
    q = q_hat(1 - Pc[np.arange(len(yc)), yc], alpha)
    lv, nd = lca(sets_lac(Pt, q))
    r["lac_lca"] = (evaluate(lv, nd, yt), per_class_worst(lv, nd, yt))
    # aps + lca
    q = q_hat(aps_score(Pc, yc), alpha)
    lv, nd = lca(sets_aps(Pt, q))
    r["aps_lca"] = (evaluate(lv, nd, yt), per_class_worst(lv, nd, yt))
    # mondrian by predicted class (fall back to global q when a class has < 20 calibration frames)
    gq = q_hat(1 - Pc[np.arange(len(yc)), yc], alpha)
    pc = Pc.argmax(1)
    qs = {c: (q_hat((1 - Pc[np.arange(len(yc)), yc])[pc == c], alpha) if (pc == c).sum() >= 20 else gq) for c in range(len(classes))}
    qv = np.array([qs[c] for c in Pt.argmax(1)])
    S = (1 - Pt) <= qv[:, None]
    S[np.arange(len(Pt)), Pt.argmax(1)] = True
    lv, nd = lca(S)
    r["mondrian_cls"] = (evaluate(lv, nd, yt), per_class_worst(lv, nd, yt))
    # mondrian day/night
    qd = {d: (q_hat((1 - Pc[np.arange(len(yc)), yc])[night[cal] == d], alpha) if (night[cal] == d).sum() >= 50 else gq) for d in (0, 1)}
    qv = np.array([qd[d] for d in night[te]])
    S = (1 - Pt) <= qv[:, None]
    S[np.arange(len(Pt)), Pt.argmax(1)] = True
    lv, nd = lca(S)
    r["mondrian_dn"] = (evaluate(lv, nd, yt), per_class_worst(lv, nd, yt))
    return r


res = {"alpha": {}, "cost_sweep": {}}
rng = np.random.default_rng(SEED)
ul = np.unique(loc)
splits = []
for rep in range(40):
    a = np.isin(loc, rng.permutation(ul)[: len(ul) // 2])
    splits.append((np.where(a)[0], np.where(~a)[0]))
for alpha in (0.10, 0.20):
    agg = {}
    for cal, te in splits:
        for k, (ev, worst) in run_split(cal, te, alpha).items():
            d = agg.setdefault(k, {m: [] for m in list(ev) + ["worst_class_answered_acc"]})
            for m_, v in ev.items():
                d[m_].append(v)
            d["worst_class_answered_acc"].append(worst)
    res["alpha"][str(alpha)] = {k: {m: {"mean": float(np.nanmean(v)), "sd": float(np.nanstd(v))} for m, v in d.items()}
                                for k, d in agg.items()}
    print(alpha, {k: {m: round(v["mean"], 3) for m, v in d.items() if m in ("review", "answered_acc", "species_share")}
                  for k, d in res["alpha"][str(alpha)].items()}, flush=True)
# cost-sensitive sweep: temperature re-fitted on the calibration half
for w in (1.5, 2, 3, 4, 6, 10, 20):
    rows = []
    for cal, te in splits:
        T = fit_temperature(LG[cal], y[cal])[0]
        lv, nd = cost_rule(softmax(LG[te] / T), w)
        ev = evaluate(lv, nd, y[te])
        ev["worst_class"] = per_class_worst(lv, nd, y[te])
        rows.append(ev)
    res["cost_sweep"][str(w)] = {m: float(np.nanmean([r[m] for r in rows])) for m in rows[0]}
    print("cost w", w, {k: round(v, 3) for k, v in res["cost_sweep"][str(w)].items()}, flush=True)

# flat curve (same splits) for the figure
flat = []
for t in np.linspace(0.3, 0.999, 40):
    rr = []
    for cal, te in splits[:10]:
        T = fit_temperature(LG[cal], y[cal])[0]
        P = softmax(LG[te] / T)
        ans = P.max(1) >= t
        lv, nd = np.where(ans, 0, 4), np.where(ans, P.argmax(1), 0)
        e = evaluate(lv, nd, y[te])
        rr.append((e["review"], e["answered_acc"]))
    flat.append(np.nanmean(np.array(rr), 0).tolist())
res["flat_curve"] = flat
jdump(res, out / "results.json")

plt = plt_style()
fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
cols = {"flat": PAL["orange"], "lac_lca": PAL["blue"], "aps_lca": PAL["aqua"], "mondrian_cls": PAL["violet"], "mondrian_dn": PAL["magenta"]}
fl = np.array(flat)
ax[0].plot(100 * fl[:, 0], 100 * fl[:, 1], color=PAL["orange"], label="flat threshold sweep")
for k, c in cols.items():
    if k == "flat":
        continue
    xs = [100 * res["alpha"][a][k]["review"]["mean"] for a in ("0.1", "0.2")]
    ys = [100 * res["alpha"][a][k]["answered_acc"]["mean"] for a in ("0.1", "0.2")]
    ax[0].plot(xs, ys, color=c, marker="o", ms=6, label=k + " (α 0.1, 0.2)")
cw = res["cost_sweep"]
ax[0].plot([100 * v["review"] for v in cw.values()], [100 * v["answered_acc"] for v in cw.values()], color=PAL["red"], marker="s",
           ms=5, label="cost-sensitive (w sweep)")
ax[0].set_xlabel("images needing human review (%)")
ax[0].set_ylabel("accuracy of answered nodes (%)")
ax[0].set_title("Review workload vs reliability (calibrated on other cameras)")
ax[0].legend(fontsize=7.5, loc="lower right")
names = ["flat", "lac_lca", "aps_lca", "mondrian_cls", "mondrian_dn"]
v = [res["alpha"]["0.1"][k]["worst_class_answered_acc"]["mean"] for k in names]
ax[1].bar(range(len(names)), v, color=[cols[k] for k in names])
for i, x in enumerate(v):
    ax[1].text(i, x + 0.01, f"{x:.2f}", ha="center", fontsize=8)
ax[1].set_xticks(range(len(names)), names, fontsize=8)
ax[1].set_ylim(0, 1.0)
ax[1].set_title("Worst-class answered accuracy (α = 0.10, classes with ≥ 15 answered)")
fig.tight_layout()
savefig(fig, "exp05b_better_abstention.png")
