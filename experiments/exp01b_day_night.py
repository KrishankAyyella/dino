"""
exp01b_day_night.py -- extra to exp01: does the iNat-trained probe fail more at night on LILA frames?
===================================================================================================
LILA timestamps (SWG/WCS) split the 3,325 evaluation crops into day (06:00-17:59 local clock as stored) and night
(18:00-05:59); night frames are overwhelmingly infrared / flash images. Same clean iNat-only probe, no retraining.
This is only a proxy for real Kaziranga night-IR performance (different sensors and species mix).
Outputs: experiments/exp01b_day_night/results.json, experiments/exp01b_day_night.png
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from common import *  # noqa

seed_all()
out = EXP / "exp01b_day_night"
out.mkdir(exist_ok=True)
B = Bundle(EXP / "baseline/clean_mlp/probe_dinov2_vits14.joblib")
L = lila_set("eval")
meta = L["meta"]
cls = B.classes
y = np.array([cls.index(n) for n in L["name"]])
pred = B.logits(L["X"]).argmax(1)
dt = pd.to_datetime(meta["datetime"], errors="coerce", format="mixed")
hour = dt.dt.hour.values
ok = ~np.isnan(hour.astype(float))
night = ((hour < 6) | (hour >= 18)) & ok
day = (~night) & ok
loc = meta["location"].values
res = {"n_with_timestamp": int(ok.sum()), "n_total": int(len(y))}
for name, m in (("day", day), ("night", night)):
    ci = cluster_bootstrap(lambda i, m=m: float((pred[i][m[i]] == y[i][m[i]]).mean()) if m[i].any() else np.nan, loc, n_boot=300)
    res[name] = {"n": int(m.sum()), "accuracy": float((pred[m] == y[m]).mean()),
                 "accuracy_ci95_by_location": ci, "macro_f1_support>=10": macro_f1(y[m], pred[m], 10),
                 "per_class_acc": {cls[c]: float((pred[m & (y == c)] == c).mean()) for c in sorted(set(y[m]))
                                   if (m & (y == c)).sum() >= 10}}
common = [c for c in res["day"]["per_class_acc"] if c in res["night"]["per_class_acc"]]
res["classes_with_>=10_in_both"] = common
res["night_minus_day_accuracy_same_classes"] = float(np.mean([res["night"]["per_class_acc"][c] - res["day"]["per_class_acc"][c] for c in common]))
hist = np.bincount(hour[ok].astype(int), minlength=24)
res["frames_per_hour"] = hist.tolist()
jdump(res, out / "results.json")

plt = plt_style()
fig, ax = plt.subplots(1, 2, figsize=(11, 4), gridspec_kw={"width_ratios": [1, 1.4]})
ax[0].bar(range(24), hist, color=[PAL["ink2"] if (h < 6 or h >= 18) else PAL["yellow"] for h in range(24)])
ax[0].set_xlabel("hour of day")
ax[0].set_ylabel("LILA evaluation frames")
ax[0].set_title("Frames per hour (grey = night)")
x = np.arange(len(common))
ax[1].bar(x - 0.2, [res["day"]["per_class_acc"][c] for c in common], 0.38, color=PAL["yellow"], label=f"day (n={res['day']['n']})")
ax[1].bar(x + 0.2, [res["night"]["per_class_acc"][c] for c in common], 0.38, color=PAL["ink2"], label=f"night (n={res['night']['n']})")
ax[1].set_xticks(x, common, rotation=60, ha="right", fontsize=7)
ax[1].set_ylabel("per-class accuracy")
ax[1].set_title(f"Day {res['day']['accuracy']:.1%} vs night {res['night']['accuracy']:.1%} overall accuracy")
ax[1].legend(fontsize=8)
fig.tight_layout()
savefig(fig, "exp01b_day_night.png")
print(json.dumps({k: v for k, v in res.items() if k not in ("frames_per_hour",)}, indent=1)[:2500])
