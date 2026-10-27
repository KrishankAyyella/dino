"""
exp15_finetune_eval.py -- PLAN 5.1 (CPU-sized): evaluate the fine-tuned DINOv2-S (last 2 blocks + linear head, 2 epochs on iNat + Asia crops,
experiments/finetune_gpu.py, data/finetune_cpu/best.pt) against the frozen-backbone heads on LILA field crops and the old iNat test split.
Fine-tune training excluded the old val/test photos. Outputs experiments/exp15/results.json, experiments/exp15_finetune_eval.png
"""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))
from common import *  # noqa
from backbone import load_dinov2
from torch.utils.data import DataLoader
import torch.nn as nn

seed_all()
out = EXP / "exp15"
out.mkdir(exist_ok=True)
ck = torch.load(DATA / "finetune_cpu/best.pt", map_location="cpu")
classes = ck["classes"]
bb = load_dinov2("dinov2_vits14", "cpu")
head = nn.Linear(384, len(classes))
sd = ck["state"]
bb.load_state_dict({k[3:]: v for k, v in sd.items() if k.startswith("bb.")})
head.load_state_dict({k[5:]: v for k, v in sd.items() if k.startswith("head.")})
bb.eval()
tf = adv().tf_eval()


def logits(files):
    dl = DataLoader(ImgDS(files, tf), batch_size=64, num_workers=3)
    out_ = np.zeros((len(files), len(classes)), np.float32)
    with torch.no_grad():
        for x, i in dl:
            out_[i.numpy()] = head(bb(x)).numpy()
    return out_


E = lila_set("eval")
yE = np.array([classes.index(n) for n in E["name"]])
loc = E["meta"]["location"].values
LG = logits(E["files"])
p = LG.argmax(1)
cls_o, files_o, yo = list_images(DATA / "crops")
itr, ival, ite = inat_split(yo)
pt = logits([files_o[i] for i in ite]).argmax(1)
D = lila_set("dense")
yD = np.array([classes.index(n) for n in D["name"]])
seq = np.unique(D["meta"]["sequence"].values, return_inverse=True)[1]
LD = logits(D["files"])
import policy
Pd = policy.aggregate_sequences(softmax(LD), seq)
B2 = Bundle(ROOT / "pipeline/models_clean_v2/probe_dinov2_vits14.joblib")
res = {"finetuned": {"lila_acc": float((p == yE).mean()), "lila_acc_ci95": cluster_bootstrap(lambda i: float((p[i] == yE[i]).mean()), loc, n_boot=300),
                     "lila_macro_f1": macro_f1(yE, p, 20), "lila_macro_f1_ci95": cluster_bootstrap(lambda i: macro_f1(yE[i], p[i], 20), loc, n_boot=300),
                     "inat_test_acc": float((pt == yo[ite]).mean()), "dense_frame_acc": float((LD.argmax(1) == yD).mean()),
                     "dense_burst_avg_acc": float((Pd.argmax(1) == yD).mean())},
       "frozen_v2_reference": {"lila_acc": 0.7483, "lila_macro_f1": 0.7461, "inat_test_acc": 0.9344},
       "frozen_v1_reference": {"lila_acc": 0.7257, "lila_macro_f1": 0.7296, "inat_test_acc": 0.9276},
       "setup": "last 2 blocks + norm + linear head, AdamW lr 1e-5/1e-3, 2 epochs, bs 32, CPU, 28.8 min; train = old iNat train rows + Asia crops (16.6k), val = 15 % random holdout"}
Pv2 = B2.probs(D["X"])
res["frozen_v2_reference"]["dense_frame_acc"] = float((Pv2.argmax(1) == yD).mean())
res["frozen_v2_reference"]["dense_burst_avg_acc"] = float((policy.aggregate_sequences(Pv2, seq).argmax(1) == yD).mean())
jdump(res, out / "results.json")
print(json.dumps(res, indent=1))
plt = plt_style()
fig, ax = plt.subplots(figsize=(7, 4))
lab = ["LILA acc", "LILA macro-F1", "iNat test acc", "dense frame acc", "dense burst-avg acc"]
f = res["finetuned"]
fv = [f["lila_acc"], f["lila_macro_f1"], f["inat_test_acc"], f["dense_frame_acc"], f["dense_burst_avg_acc"]]
r_ = res["frozen_v2_reference"]
rv = [r_["lila_acc"], r_["lila_macro_f1"], r_["inat_test_acc"], r_["dense_frame_acc"], r_["dense_burst_avg_acc"]]
x = np.arange(5)
ax.bar(x - 0.2, rv, 0.38, color=PAL["blue"], label="frozen backbone (models_clean_v2)")
ax.bar(x + 0.2, fv, 0.38, color=PAL["orange"], label="fine-tuned last 2 blocks")
for i, (a, b) in enumerate(zip(rv, fv)):
    ax.text(i - 0.2, a + 0.01, f"{a:.2f}", ha="center", fontsize=7)
    ax.text(i + 0.2, b + 0.01, f"{b:.2f}", ha="center", fontsize=7)
ax.set_xticks(x, lab, fontsize=8)
ax.set_ylim(0.5, 1.0)
ax.legend(fontsize=8, loc="lower right")
ax.set_title("CPU-sized fine-tuning vs frozen backbone")
fig.tight_layout()
savefig(fig, "exp15_finetune_eval.png")
