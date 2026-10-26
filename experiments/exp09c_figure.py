"""exp09c_figure.py -- one 300-dpi summary figure for the exp09 pilots (reads exp09_pilots/*.json)."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from common import *  # noqa

r = json.loads((EXP / "exp09_pilots/results.json").read_text())
f = json.loads((EXP / "exp09_pilots/followups.json").read_text())
a = json.loads((EXP / "exp09_pilots/label_audit.json").read_text())
plt = plt_style()
fig, ax = plt.subplots(2, 3, figsize=(16, 9))
# (a) label-free stack, dense set
st = f["b_stack_dense"]
keys = ["0_baseline_frame", "1_+sequence_avg", "2_+target_std+EM", "3_+ORACLE_species_list"]
labs = ["frame-level\nbaseline", "+ sequence\naveraging", "+ target re-std\n+ EM prior", "+ site species\nlist (oracle)"]
v = [st[k]["acc"] for k in keys]
ax[0, 0].bar(range(4), v, color=[PAL["ink2"], PAL["blue"], PAL["violet"], PAL["aqua"]])
for i, x in enumerate(v):
    ax[0, 0].text(i, x + 0.01, f"{x:.1%}", ha="center", fontsize=8)
ax[0, 0].set_xticks(range(4), labs, fontsize=7.5)
ax[0, 0].set_ylim(0.5, 0.9)
ax[0, 0].set_ylabel("accuracy (camera-dense LILA set)")
ax[0, 0].set_title("a  Label-free fixes stack: +12 pt without field labels")
# (b) ecological false records
e = r["P8_ecological_false_records"]
pol = ["argmax_every_frame", "threshold_0.9", "sequence_avg", "sequence_avg+threshold_0.9", "sequence_avg+thr0.9+>=2_sequences"]
pl = ["argmax\nevery frame", "conf>=0.9", "sequence\navg", "seq avg\n+conf>=0.9", "seq+conf>=0.9\n+>=2 seqs"]
x = np.arange(len(pol))
ax[0, 1].bar(x - 0.2, [e[p]["false_records"] for p in pol], 0.38, color=PAL["red"], label="false species-at-camera records")
ax[0, 1].bar(x + 0.2, [e[p]["true_records"] for p in pol], 0.38, color=PAL["blue"], label="true records")
ax[0, 1].axhline(e["n_true_camera_species"], color=PAL["ink2"], ls="--", lw=1)
ax[0, 1].text(4.4, e["n_true_camera_species"] + 8, f"{e['n_true_camera_species']} true camera-species pairs", ha="right", fontsize=7.5)
ax[0, 1].set_xticks(x, pl, fontsize=7)
ax[0, 1].set_title(f"b  Ecological view: {e['argmax_every_frame']['false_record_share']:.0%} of naive species records are false")
ax[0, 1].legend(fontsize=7.5)
# (c) active learning
al = r["P9_active_learning"]
for k, c in (("random", PAL["blue"]), ("entropy", PAL["orange"]), ("kcenter", PAL["violet"])):
    ax[0, 2].errorbar(al[k]["budget_total_labels"], al[k]["macro_f1_mean"], al[k]["macro_f1_sd"], color=c, marker="o", ms=4,
                      capsize=2, label=k)
ax[0, 2].set_xscale("log")
ax[0, 2].set_xticks(al["random"]["budget_total_labels"], [str(b_) for b_ in al["random"]["budget_total_labels"]])
ax[0, 2].minorticks_off()
ax[0, 2].set_xlabel("labelled field images (6 species, total)")
ax[0, 2].set_ylabel("macro-F1, held-out cameras")
ax[0, 2].set_title("c  Which field images to label first? random wins (cold start)")
ax[0, 2].legend(fontsize=8)
# (d) crop resolution
b = r["P7_crop_resolution"]["bins"]
ax[1, 0].bar(range(len(b)), [z["acc"] for z in b], color=PAL["blue"])
ax[1, 0].set_xticks(range(len(b)), [f"{z['lo']:.0f}-{z['hi']:.0f}" for z in b], fontsize=7.5)
ax[1, 0].set_xlabel("detector box side (px), quintiles")
ax[1, 0].set_ylim(0.5, 0.85)
ax[1, 0].set_ylabel("accuracy")
ax[1, 0].set_title("d  Small boxes AND close-ups fail (inverted U)")
# (e) audit
cnt = a["counts"]
names = ["not identifiable", "partial view", "fine-grained", "clear model error", "label doubtful"]
vals = [cnt["not_identifiable"], cnt["partial_view"], cnt["fine_grained"], cnt["clear_model_error"], cnt["label_doubtful"]]
ax[1, 1].barh(range(5), vals, color=[PAL["ink2"], PAL["yellow"], PAL["orange"], PAL["red"], PAL["violet"]])
for i, v_ in enumerate(vals):
    ax[1, 1].text(v_ + 0.2, i, str(v_), va="center", fontsize=8)
ax[1, 1].set_yticks(range(5), names)
ax[1, 1].invert_yaxis()
ax[1, 1].set_xlabel("of 48 random misclassified LILA crops (non-expert audit)")
ax[1, 1].set_title("e  What the 'errors' are")
# (f) what did not help
items = [("simulated IR, night acc", r["P6_simulated_IR_on_real_night"]["clean+IR_twins_of_train"]["lila_night_acc"]
          - r["P6_simulated_IR_on_real_night"]["clean"]["lila_night_acc"]),
         ("activity prior (yaml), acc", r["P4_activity_prior"]["prior_strength_0.7"]["acc"] - r["P4_activity_prior"]["baseline"]["acc"]),
         ("EM prior alone, acc", r["P2_label_shift_EM"]["eval.source_scaler"]["after_EM"]["acc"] - r["P2_label_shift_EM"]["eval.source_scaler"]["before"]["acc"]),
         ("target re-std alone, acc", r["P1_target_restandardisation"]["eval"]["restandardised_on_target"]["acc"] - r["P1_target_restandardisation"]["eval"]["baseline"]["acc"]),
         ("re-std + EM (other cameras), acc", f["c_eval_target_std+EM_from_other_cameras"]["acc_after"] - f["c_eval_target_std+EM_from_other_cameras"]["acc_before"]),
         ("self-training, acc", f["a_self_training_source_space"]["acc_after"] - f["a_self_training_source_space"]["acc_before"]),
         ("sequence averaging (dense), acc", st["1_+sequence_avg"]["acc"] - st["0_baseline_frame"]["acc"]),
         ("oracle species list (eval), acc", r["P3_site_species_list"]["eval"]["ORACLE_site_list"]["acc"] - r["P3_site_species_list"]["eval"]["baseline"]["acc"])]
vv = [100 * z[1] for z in items]
ax[1, 2].barh(range(len(items)), vv, color=[PAL["blue"] if z > 0.5 else (PAL["red"] if z < -0.5 else PAL["ink2"]) for z in vv])
ax[1, 2].set_yticks(range(len(items)), [z[0] for z in items], fontsize=7.5)
ax[1, 2].axvline(0, color=PAL["ink"], lw=0.8)
ax[1, 2].set_xlim(min(vv) - 2.5, max(vv) + 2)
for i, z in enumerate(vv):
    ax[1, 2].text(z + (0.3 if z >= 0 else -0.3), i, f"{z:+.1f}", va="center", ha="left" if z >= 0 else "right", fontsize=7.5)
ax[1, 2].invert_yaxis()
ax[1, 2].set_xlabel("change in accuracy (points)")
ax[1, 2].set_title("f  What helps at a new site, label-free")
fig.tight_layout()
savefig(fig, "exp09_pilots.png")
