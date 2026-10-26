"""
exp05_taxonomy_abstention.py -- Experiment 5: abstain at the right taxonomic level
=================================================================================
Tree: species -> genus -> family -> order (experiments/taxonomy.json, built by build_taxonomy.py
from species.yaml + the iNaturalist taxa API). A prediction is a NODE of the tree, or "human
review" (root). Three policies, all on the same temperature-scaled softmax:

  flat        answer the top-1 species if max-prob >= t, else human review. t is the smallest value
              whose accuracy on the calibration set is >= 1 - alpha (no guarantee).
  lac_lca     split-conformal set C(x) = {s : 1 - p_s <= qhat} (always containing the argmax); the
              answer is the lowest tree node containing all of C(x) (LCA); root -> human review.
  mass_hier   split-conformal on the *tree*: take the top-1 species' ancestor chain
              species < genus < family < order and answer the lowest node whose probability mass
              exceeds qhat; root -> human review. Nonconformity of a calibration image =
              mass of the largest chain node that does NOT contain its true species.
Both conformal rules cover the true species in the answered node with probability >= 1 - alpha
under exchangeability of calibration and test (finite-sample corrected quantile).

Calibration / test scenarios (alpha = 0.10 headline, sweep in json):
  A in-domain     calibrate on iNat val, test iNat test
  B shifted       calibrate on iNat val, test LILA frames          (exchangeability broken)
  C site-aware    calibrate on LILA cameras, test on *other* LILA cameras (40 random camera splits)
  C(n)            as C but with only n labelled field images for calibration
Reported: coverage (true species inside the answered node; root=human review counts as covering), human-review %, accuracy of the
answered set (= coverage among answered), share of answers per tree level.
Outputs: experiments/exp05_taxonomy_abstention/results.json, experiments/exp05_taxonomy_abstention.png
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from common import *  # noqa

seed_all()
out = EXP / "exp05_taxonomy_abstention"
out.mkdir(exist_ok=True)
B = Bundle(EXP / "baseline/clean_mlp/probe_dinov2_vits14.joblib")
classes = B.classes
tax = load_taxonomy()
LEVELS = ["species", "genus", "family", "order", "root"]
ids = {l: {} for l in LEVELS}
lvl_id = np.zeros((5, len(classes)), int)
for j, c in enumerate(classes):
    names = [c, tax[c]["genus"], tax[c]["family"], tax[c]["order"], "ROOT"]
    for l, nme in enumerate(names):
        lvl_id[l, j] = ids[LEVELS[l]].setdefault(nme, len(ids[LEVELS[l]]))
onehot = [np.eye(lvl_id[l].max() + 1)[lvl_id[l]] for l in range(5)]       # (32, nodes_l)
n_nodes = {LEVELS[l]: int(lvl_id[l].max() + 1) for l in range(5)}

# ---- data ------------------------------------------------------------------
Xb, yb, _ = load08("../data/crops", "base")
itr, ival, ite = inat_split(yb)
K = lila_set("eval")
yK = np.array([classes.index(n) for n in K["name"]])
locK = K["meta"]["location"].values
Pval, Ptest = B.probs(Xb[ival]), B.probs(Xb[ite])
PK = B.probs(K["X"])
yval, ytest = yb[ival], yb[ite]


# ---- policies -----------------------------------------------------------------
def q_hat(scores, alpha):
    n = len(scores)
    k = int(np.ceil((n + 1) * (1 - alpha)))
    return np.inf if k > n else float(np.sort(scores)[k - 1])


def node_ids_for_sets(S):
    """lowest level at which the boolean set S (n x 32) sits inside ONE node -> (level, node)."""
    n = len(S)
    level = np.full(n, 4)
    node = np.zeros(n, int)
    for l in (3, 2, 1, 0):
        cnt = S.astype(float) @ onehot[l]                         # (n, nodes)
        single = (cnt > 0).sum(1) == 1
        level[single] = l
        node[single] = cnt[single].argmax(1)
    return level, node


def policy_flat(P, t):
    top, conf = P.argmax(1), P.max(1)
    ans = conf >= t
    level = np.where(ans, 0, 4)
    node = np.where(ans, top, 0)
    return level, node


def fit_flat(Pc, yc, alpha):
    conf, ok = Pc.max(1), Pc.argmax(1) == yc
    best = 1.0 + 1e-9
    for t in np.unique(np.r_[conf, 1.0]):
        a = conf >= t
        if a.sum() and ok[a].mean() >= 1 - alpha:
            best = min(best, t)
    return best


def policy_lac(P, q):
    S = (1 - P) <= q
    S[np.arange(len(P)), P.argmax(1)] = True
    return node_ids_for_sets(S)


def fit_lac(Pc, yc, alpha):
    return q_hat(1 - Pc[np.arange(len(yc)), yc], alpha)


def chain_masses(P):
    """mass of the node containing the top-1 species at each level 0..3, (n,4)."""
    top = P.argmax(1)
    return np.stack([(P @ onehot[l])[np.arange(len(P)), lvl_id[l][top]] for l in range(4)], 1), top


def fit_mass(Pc, yc, alpha):
    M, top = chain_masses(Pc)
    sc = np.zeros(len(yc))
    for i in range(len(yc)):
        for l in range(4):
            if lvl_id[l][yc[i]] == lvl_id[l][top[i]]:
                sc[i] = M[i, l - 1] if l > 0 else 0.0
                break
        else:
            sc[i] = 1.0
    return q_hat(sc, alpha)


def policy_mass(P, q):
    M, top = chain_masses(P)
    level = np.full(len(P), 4)
    for l in (3, 2, 1, 0):
        level[M[:, l] > q] = l
    node = np.array([lvl_id[l][t] if l < 4 else 0 for l, t in zip(level, top)])
    return level, node


POLICIES = {"flat": (fit_flat, policy_flat), "lac_lca": (fit_lac, policy_lac),
            "mass_hier": (fit_mass, policy_mass)}


def evaluate(level, node, P, y):
    ans = level < 4
    contains = np.array([ans_ and lvl_id[l][yy] == nd for ans_, l, nd, yy
                         in zip(ans, level, node, y)])
    # "coverage" is the conformal target: the truth lies in the returned node, where the root
    # (= send to a human) trivially contains everything.  answered_accuracy only scores real answers.
    r = {"coverage": float((contains | ~ans).mean()),
         "review_rate": float((~ans).mean()),
         "answered_accuracy": float(contains[ans].mean()) if ans.any() else float("nan"),
         "answered_correct_of_all": float(contains.mean()),
         "species_level_answers": float((level == 0).mean()),
         "species_level_accuracy": float(contains[level == 0].mean()) if (level == 0).any()
         else float("nan")}
    r["answer_level_share"] = {LEVELS[l]: float((level == l).mean()) for l in range(5)}
    return r


def run(Pc, yc, Pt, yt, alpha):
    o = {}
    for name, (fit, pol) in POLICIES.items():
        param = fit(Pc, yc, alpha)
        o[name] = evaluate(*pol(Pt, param), Pt, yt)
        o[name]["param"] = float(param)
    return o


ALPHAS = [0.02, 0.05, 0.10, 0.20, 0.30]
res = {"tree": {"nodes_per_level": n_nodes, "levels": LEVELS},
       "n": {"inat_val": int(len(yval)), "inat_test": int(len(ytest)), "lila": int(len(yK)),
             "lila_cameras": int(len(set(locK)))},
       "alphas": ALPHAS, "headline_alpha": 0.10, "T": B.T}
res["A_in_domain"] = {str(a): run(Pval, yval, Ptest, ytest, a) for a in ALPHAS}
res["B_shifted_no_recal"] = {str(a): run(Pval, yval, PK, yK, a) for a in ALPHAS}

rng = np.random.default_rng(SEED)
ul = np.unique(locK)


def split_cameras(frac=0.5):
    perm = rng.permutation(ul)
    a = np.isin(locK, perm[: int(len(ul) * frac)])
    return np.where(a)[0], np.where(~a)[0]


def agg(runs):
    keys = ["coverage", "review_rate", "answered_accuracy", "species_level_answers",
            "species_level_accuracy"]
    o = {}
    for name in POLICIES:
        o[name] = {k: {"mean": float(np.nanmean([r[name][k] for r in runs])),
                       "sd": float(np.nanstd([r[name][k] for r in runs]))} for k in keys}
        o[name]["answer_level_share"] = {
            l: float(np.mean([r[name]["answer_level_share"][l] for r in runs])) for l in LEVELS}
    return o


C = {str(a): [] for a in ALPHAS}
Cn = {str(n): [] for n in (50, 100, 200, 500)}
for rep in range(40):
    ca, te = split_cameras()
    for a in ALPHAS:
        C[str(a)].append(run(PK[ca], yK[ca], PK[te], yK[te], a))
    for n in Cn:
        sub = rng.choice(ca, size=min(int(n), len(ca)), replace=False)
        Cn[n].append(run(PK[sub], yK[sub], PK[te], yK[te], 0.10))
res["C_site_aware"] = {a: agg(r) for a, r in C.items()}
res["C_site_aware_n_calibration_images_alpha0.10"] = {n: agg(r) for n, r in Cn.items()}
# flat trade-off curve for the figure (scenario C, one camera split, test side)
ca, te = split_cameras()
curve = []
for t in np.linspace(0.3, 0.999, 60):
    lv, nd = policy_flat(PK[te], t)
    e = evaluate(lv, nd, PK[te], yK[te])
    curve.append((e["review_rate"], e["answered_accuracy"]))
res["flat_curve_example_split"] = curve
jdump(res, out / "results.json")

# ---- figure -------------------------------------------------------------------
plt = plt_style()
fig, ax = plt.subplots(1, 3, figsize=(15, 4.4))
col = {"flat": PAL["orange"], "lac_lca": PAL["blue"], "mass_hier": PAL["violet"]}
lab = {"flat": "flat softmax threshold", "lac_lca": "conformal set + LCA",
       "mass_hier": "conformal tree-mass"}
tgt = [1 - a for a in ALPHAS]
ax[0].plot([0.65, 1], [0.65, 1], color=PAL["ink2"], ls=":", lw=1, label="target 1-α")
for scen, key, ls in (("A in-domain", "A_in_domain", "-"), ("B shifted, no recal.", "B_shifted_no_recal", "--")):
    ax[0].plot(tgt, [res[key][str(a)]["lac_lca"]["coverage"] for a in ALPHAS], ls=ls,
               color=PAL["blue"], marker="o", ms=4, label=f"lac_lca, {scen}")
ax[0].plot(tgt, [res["C_site_aware"][str(a)]["lac_lca"]["coverage"]["mean"] for a in ALPHAS],
           color=PAL["aqua"], marker="o", ms=4, label="lac_lca, C site-aware calib.")
ax[0].set_xlabel("target coverage 1-α")
ax[0].set_ylabel("empirical coverage on test")
ax[0].set_title("Does the guarantee survive a new site?")
ax[0].legend(fontsize=7.5, loc="upper left")

h = res["C_site_aware"]["0.1"]
x = np.arange(3)
names = list(POLICIES)
ax[1].bar(x - 0.2, [h[n]["review_rate"]["mean"] for n in names], 0.38, color=PAL["red"],
          label="needs human review")
ax[1].bar(x + 0.2, [h[n]["species_level_answers"]["mean"] for n in names], 0.38, color=PAL["blue"],
          label="answered at species level")
for i, n in enumerate(names):
    ax[1].text(i - 0.2, h[n]["review_rate"]["mean"] + 0.012, f"{h[n]['review_rate']['mean']:.0%}",
               ha="center", fontsize=8)
    ax[1].text(i + 0.2, h[n]["species_level_answers"]["mean"] + 0.012,
               f"{h[n]['species_level_answers']['mean']:.0%}", ha="center", fontsize=8)
    ax[1].text(i, 0.93, f"answered acc.\n{h[n]['answered_accuracy']['mean']:.1%}", ha="center", fontsize=7.5)
ax[1].set_xticks(x, [lab[n] for n in names], fontsize=7.5)
ax[1].set_ylim(0, 1.05)
ax[1].set_title("α=0.10, calibrated on other LILA cameras")
ax[1].legend(fontsize=7.5, loc="center right")

cv = np.array(res["flat_curve_example_split"])
ax[2].plot(100 * cv[:, 0], 100 * cv[:, 1], color=PAL["orange"], label="flat threshold sweep")
for n, mk in (("lac_lca", "o"), ("mass_hier", "s")):
    xs = [100 * res["C_site_aware"][str(a)][n]["review_rate"]["mean"] for a in ALPHAS]
    ys = [100 * res["C_site_aware"][str(a)][n]["answered_accuracy"]["mean"] for a in ALPHAS]
    ax[2].plot(xs, ys, color=col[n], marker=mk, ms=5, label=lab[n] + " (α sweep)")
ax[2].set_xlabel("images needing human review (%)")
ax[2].set_ylabel("accuracy of the answered set (%)")
ax[2].set_title("Review workload vs answer reliability (C)")
ax[2].legend(fontsize=7.5, loc="lower right")
fig.tight_layout()
savefig(fig, "exp05_taxonomy_abstention.png")
for s in ("A_in_domain", "B_shifted_no_recal"):
    print(s, json.dumps({n: {k: round(v, 3) for k, v in r.items() if isinstance(v, float)}
                         for n, r in res[s]["0.1"].items()}, indent=0))
print("C", json.dumps({n: {k: round(v["mean"], 3) for k, v in r.items() if k != "answer_level_share"}
                       for n, r in res["C_site_aware"]["0.1"].items()}, indent=0))
