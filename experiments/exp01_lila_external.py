"""
exp01_lila_external.py -- Experiment 1: real accuracy on real camera-trap frames
================================================================================
Runs the existing pipeline/05_eval_on_dataset.py on the MegaDetector crops of
the LILA evaluation set (18 roster species found in SWG/WCS Camera Traps; see
00_build_lila_eval.py) with the leak-free iNaturalist-only probe, then adds the
per-class table, location-cluster bootstrap CIs and figures.

(05 --detect would crop with MDv5a on the fly; we crop once with
02_run_megadetector.py [identical box rule: best animal >= 0.2, 6% margin] and
point 05 at the crops, so the detector is run once for every experiment.)

pipeline/models/eval_external/eval.json is stale and is neither read nor written.
Outputs: experiments/exp01_lila_external/{05_stdout.txt,05_out/,results.json}
         experiments/exp01_lila_external.png (300 dpi)
"""
import argparse
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from common import *  # noqa

ap = argparse.ArgumentParser()
ap.add_argument("--bundle", default="experiments/baseline/clean_mlp/probe_dinov2_vits14.joblib")
ap.add_argument("--min-support", type=int, default=20)
args = ap.parse_args()
seed_all()
out = EXP / "exp01_lila_external"
out.mkdir(exist_ok=True)

# in-domain reference = the clean probe's own iNat test macro-F1
ref = json.loads((Path(args.bundle).parent / "metrics_dinov2_vits14.json").read_text())

# ---- 1. the existing script, unmodified ---------------------------------
cmd = [sys.executable, "pipeline/05_eval_on_dataset.py", "--model", args.bundle,
       "--data", "data/lila_eval/crops", "--out", str(out / "05_out"),
       "--reference-f1", str(ref["test_macro_f1"]), "--min-support", str(args.min_support)]
print(" ".join(cmd))
r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
(out / "05_stdout.txt").write_text(r.stdout + r.stderr)
if r.returncode:
    raise SystemExit(r.stderr[-2000:])
e05 = json.loads((out / "05_out/eval.json").read_text())

# ---- 2. same predictions from cached features + analysis -------------------
B = Bundle(args.bundle)
L = lila_set("eval")
cls = B.classes
y = np.array([cls.index(n) for n in L["name"]])
P = B.probs(L["X"], T=1.0)           # 05 uses the raw head (argmax is T-invariant)
pred = P.argmax(1)
acc = float((pred == y).mean())
mf_all = macro_f1(y, pred)
mf20 = macro_f1(y, pred, min_support=args.min_support)
assert abs(acc - e05["accuracy"]) < 2e-3 and abs(mf20 - e05["macro_f1_min_support"]) < 5e-3, \
    (acc, e05["accuracy"], mf20, e05["macro_f1_min_support"])

meta = L["meta"]
loc = meta["location"].values
seq = meta["sequence"].values
ci_acc = cluster_bootstrap(lambda i: float((pred[i] == y[i]).mean()), loc)
ci_f1 = cluster_bootstrap(lambda i: macro_f1(y[i], pred[i], args.min_support), loc)

rep = per_class_report(y, pred, cls)
for c, v in rep.items():
    m = meta["class"] == c
    v["n_locations"] = int(meta.loc[m, "location"].nunique())
    v["n_sequences"] = int(meta.loc[m, "sequence"].nunique())
    v["reliable(>=min_support)"] = v["support"] >= args.min_support

# blanks: frames where MegaDetector found no animal (never reach the classifier)
det_n = {}
import glob
for fp in glob.glob(str(DATA / "detections/lila_eval_w*.jsonl")):
    for line in open(fp):
        j = json.loads(line)
        k = j["file"].split("/")[0]
        has = any(d["category"] == "1" and d["conf"] >= 0.2 for d in j["detections"])
        a = det_n.setdefault(k, [0, 0])
        a[0] += 1
        a[1] += int(has)
blank = {k: {"frames": v[0], "with_animal_box": v[1],
             "blank_rate": 1 - v[1] / v[0]} for k, v in sorted(det_n.items())}

# top confusions
conf = {}
for t, p in zip(y, pred):
    if t != p:
        conf[(cls[t], cls[p])] = conf.get((cls[t], cls[p]), 0) + 1
top_conf = [{"true": a, "pred": b, "n": n}
            for (a, b), n in sorted(conf.items(), key=lambda kv: -kv[1])[:15]]

# in-domain (iNat test) per-class F1 for the same classes, from the clean run
indom = {c: v["f1-score"] for c, v in ref["report"].items() if isinstance(v, dict)
         and c in cls}

res = {
    "setup": {"probe": args.bundle, "head": ref["head"], "trained_on": "iNaturalist crops only "
              "(+2 augmented views, no night twins, no LILA)", "lila_datasets":
              "SWG Camera Traps + WCS Camera Traps", "n_images": int(len(y)),
              "n_locations": int(len(set(loc))), "n_sequences": int(len(set(seq))),
              "n_classes_present": int(len(set(y))), "min_support": args.min_support,
              "seed": SEED},
    "in_domain_test": {"accuracy": ref["test_accuracy"], "macro_f1": ref["test_macro_f1"]},
    "lila_external": {"accuracy": acc, "accuracy_ci95_by_location": ci_acc,
                      "macro_f1_support>=min": mf20, "macro_f1_ci95_by_location": ci_f1,
                      "macro_f1_all_present_classes": mf_all,
                      "n_classes_support>=min": int(sum(v["support"] >= args.min_support
                                                        for v in rep.values())),
                      "domain_gap_macro_f1": mf20 - ref["test_macro_f1"],
                      "domain_gap_accuracy": acc - ref["test_accuracy"]},
    "script_05_eval_json": e05,
    "per_class": rep,
    "per_class_in_domain_f1": indom,
    "blank_rate_by_class": blank,
    "top_confusions": top_conf,
    "notes": ["Labels in SWG/WCS are sequence-level: a frame inherits its sequence label, so a "
              "small share of 'errors' can be label noise (another species or no animal).",
              "wild_boar and leopard in these datasets come partly from non-Indian sites "
              "(WCS global), so they mix site shift with sub-population shift.",
              "Classes below min_support are listed but excluded from the headline macro-F1."]}
jdump(res, out / "results.json")

# ---- 3. figure -------------------------------------------------------------
plt = plt_style()
fig, ax = plt.subplots(1, 2, figsize=(12, 5.2), gridspec_kw={"width_ratios": [1, 1.15]})
rows = [c for c in cls if c in rep and rep[c]["support"] >= args.min_support]
rows.sort(key=lambda c: rep[c]["f1"])
yy = np.arange(len(rows))
ax[0].barh(yy + 0.2, [indom.get(c, np.nan) for c in rows], 0.38, color=PAL["blue"],
           label="iNaturalist test (in-domain)")
ax[0].barh(yy - 0.2, [rep[c]["f1"] for c in rows], 0.38, color=PAL["orange"],
           label="LILA camera-trap frames")
ax[0].set_yticks(yy, [f"{c} ({rep[c]['support']})" for c in rows], fontsize=7.5)
ax[0].set_xlabel("per-class F1")
ax[0].set_xlim(0, 1)
ax[0].set_title(f"Accuracy {acc:.1%}, macro-F1 {mf20:.3f} on LILA vs "
                f"{ref['test_accuracy']:.1%} / {ref['test_macro_f1']:.3f} in-domain")
ax[0].legend(loc="lower right", fontsize=8)
present = sorted(set(y))
cols = sorted(set(y) | set(pred))
cm = np.zeros((len(present), len(cols)))
for t, p in zip(y, pred):
    cm[present.index(t), cols.index(p)] += 1
cmn = cm / cm.sum(1, keepdims=True)
im = ax[1].imshow(cmn, cmap="Blues", vmin=0, vmax=1, aspect="auto")
ax[1].set_xticks(range(len(cols)), [cls[c] for c in cols], rotation=90, fontsize=6.5)
ax[1].set_yticks(range(len(present)), [cls[c] for c in present], fontsize=6.5)
ax[1].set_title("Row-normalised confusion (LILA crops)")
ax[1].grid(False)
plt.colorbar(im, ax=ax[1], fraction=0.035)
fig.tight_layout()
savefig(fig, "exp01_lila_external.png")
print(json.dumps(res["lila_external"], indent=1))
