"""
exp14_sequence_model.py -- PLAN 5.2 (CPU-sized): does a LEARNED burst aggregator beat mean log-probability averaging?
====================================================================================================================
Real LILA sequences of the camera-dense set (1,164 sequences, 1,900 frames in multi-frame sequences). Per-frame input = the probe's log-probabilities
(models_clean_v2) and the frozen DINOv2 feature. 5-fold CAMERA-disjoint CV (a camera's sequences never appear in both train and test).
  mean_logprob      baseline of exp09 / the shipped tool
  conf_weighted     weights = softmax(w * max-prob) with w learned (1 parameter) -- confidence-weighted log-prob average
  attn_pool         learned per-frame weight from [logprob stats, max-prob, entropy, frame feature PCA-32] (tiny MLP) then weighted log-prob average
  field_head_frame / field_head_mean   CONTROL: MLP head trained on the same field frames (camera-disjoint folds), frame-level / mean-aggregated
  set_transformer   2-layer permutation-invariant transformer over [feature(384)->64, logprob(32)] tokens, residual to the mean log-prob; trained 60 epochs
Scored on frames of MULTI-frame test sequences (accuracy, macro-F1), 5 CV repeats with different camera folds.
A GPU is not needed at this size; larger sequence models/fine-tuning are in experiments/finetune_gpu.py.
Outputs: experiments/exp14/results.json, experiments/exp14_sequence_model.png
"""
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.decomposition import PCA
from sklearn.model_selection import GroupKFold

sys.path.insert(0, str(Path(__file__).parent))
from common import *  # noqa

seed_all()
out = EXP / "exp14"
out.mkdir(exist_ok=True)
torch.set_num_threads(4)
B = Bundle(ROOT / "pipeline/models_clean_v2/probe_dinov2_vits14.joblib")
classes = B.classes
C = len(classes)
D = lila_set("dense")
y = np.array([classes.index(n) for n in D["name"]])
seq = np.unique(D["meta"]["sequence"].values, return_inverse=True)[1]
cam = D["meta"]["location"].values
LP = np.log(B.probs(D["X"]) + 1e-12).astype(np.float32)
Pm = np.exp(LP)
Z = PCA(32, random_state=0).fit_transform(D["X"]).astype(np.float32)
Zs = (Z - Z.mean(0)) / (Z.std(0) + 1e-6)
F = D["X"].astype(np.float32)
F = (F - F.mean(0)) / (F.std(0) + 1e-6)
mx = Pm.max(1, keepdims=True)
ent = -(Pm * LP).sum(1, keepdims=True)
sizes = np.bincount(seq)[seq]
seqs = [np.where(seq == s)[0] for s in range(seq.max() + 1)]


def agg_mean(idx):
    return LP[idx].mean(0)


class ConfW(nn.Module):
    def __init__(self):
        super().__init__()
        self.w = nn.Parameter(torch.tensor(1.0))

    def forward(self, lp, st):
        a = torch.softmax(self.w * st[:, :1], 0)
        return (a * lp).sum(0)


class Attn(nn.Module):
    def __init__(self, din):
        super().__init__()
        self.f = nn.Sequential(nn.Linear(din, 32), nn.ReLU(), nn.Linear(32, 1))

    def forward(self, lp, st):
        a = torch.softmax(self.f(st).squeeze(-1), 0)
        return (a[:, None] * lp).sum(0)


class SetT(nn.Module):
    def __init__(self):
        super().__init__()
        self.inp = nn.Linear(384 + C, 64)
        self.enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(64, 4, 128, dropout=0.1, batch_first=True), 2)
        self.out = nn.Linear(64, C)

    def forward(self, lp, feats):
        h = self.enc(self.inp(torch.cat([feats, lp], 1))[None])[0]
        return lp.mean(0) + self.out(h.mean(0))


def train(model, kind, tr_seqs, epochs, lr):
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    stats = torch.from_numpy(np.c_[mx, ent, Zs])
    feats = torch.from_numpy(F)
    lp = torch.from_numpy(LP)
    rng = np.random.default_rng(0)
    for ep in range(epochs):
        model.train()
        for s in rng.permutation(len(tr_seqs)):
            idx = tr_seqs[s]
            if len(idx) < 2:
                continue
            inp = feats[idx] if kind == "set" else stats[idx]
            logit = model(lp[idx], inp)
            loss = nn.functional.cross_entropy(logit[None], torch.tensor([y[idx[0]]]))
            opt.zero_grad()
            loss.backward()
            opt.step()
    model.eval()
    return model


def predict(model, kind, idx):
    stats = torch.from_numpy(np.c_[mx, ent, Zs])
    feats = torch.from_numpy(F)
    lp = torch.from_numpy(LP)
    with torch.no_grad():
        return model(lp[idx], feats[idx] if kind == "set" else stats[idx]).numpy()


res = {"n_frames": int(len(y)), "n_sequences": int(len(seqs)), "multi_frame_sequences": int(sum(len(s) > 1 for s in seqs)), "runs": []}
method_names = ["frame_level", "mean_logprob", "conf_weighted", "attn_pool", "set_transformer", "field_head_frame", "field_head_mean"]
for rep in range(3):
    rng = np.random.default_rng(rep)
    ucam = np.unique(cam)
    cam_group = {c: rng.integers(0, 10 ** 6) for c in ucam}
    groups = np.array([cam_group[c] for c in cam])
    seq_cam = np.array([groups[s[0]] for s in seqs])
    for fold, (tr, te) in enumerate(GroupKFold(5).split(np.zeros(len(seqs)), groups=seq_cam)):
        tr_seqs = [seqs[i] for i in tr]
        te_seqs = [seqs[i] for i in te if len(seqs[i]) > 1]
        if not te_seqs:
            continue
        models = {"conf_weighted": (ConfW(), "stat", 8, 0.05), "attn_pool": (Attn(2 + 32), "stat", 8, 0.003), "set_transformer": (SetT(), "set", 6, 0.0005)}
        trained = {k: (train(m, kind, tr_seqs, ep, lr), kind) for k, (m, kind, ep, lr) in models.items()}
        # CONTROL: a field-trained frame head (same field labels as the learned aggregators see), frame-level and mean-aggregated
        tr_frames = np.concatenate(tr_seqs)
        hf = MLPHead(seed=rep).fit(D["X"][tr_frames], y[tr_frames], C)
        LPf = np.log(softmax(hf.logits(D["X"])) + 1e-12)
        correct = {k: [] for k in method_names}
        labels = []
        preds = {k: [] for k in method_names}
        for idx in te_seqs:
            labels += [y[idx[0]]] * len(idx)
            preds["frame_level"] += LP[idx].argmax(1).tolist()
            preds["mean_logprob"] += [int(agg_mean(idx).argmax())] * len(idx)
            preds["field_head_frame"] += LPf[idx].argmax(1).tolist()
            preds["field_head_mean"] += [int(LPf[idx].mean(0).argmax())] * len(idx)
            for k, (m, kind) in trained.items():
                preds[k] += [int(predict(m, kind, idx).argmax())] * len(idx)
        labels = np.array(labels)
        r = {"rep": rep, "fold": fold, "n_test_frames": int(len(labels))}
        for k in method_names:
            p = np.array(preds[k])
            r[k] = {"acc": float((p == labels).mean()), "macro_f1": macro_f1(labels, p, 5)}
        res["runs"].append(r)
        print(rep, fold, {k: round(r[k]["acc"], 3) for k in method_names}, flush=True)
summ = {}
for k in method_names:
    v = np.array([r[k]["acc"] for r in res["runs"]])
    w = np.array([r["n_test_frames"] for r in res["runs"]], float)
    summ[k] = {"acc_weighted_mean": float((v * w).sum() / w.sum()), "acc_sd_over_folds": float(v.std(ddof=1)),
               "macro_f1_mean": float(np.mean([r[k]["macro_f1"] for r in res["runs"]]))}
for k in method_names[2:]:
    d = np.array([r[k]["acc"] - r["mean_logprob"]["acc"] for r in res["runs"]])
    summ[k]["diff_vs_mean_logprob_mean"] = float(d.mean())
    summ[k]["diff_vs_mean_logprob_se"] = float(d.std(ddof=1) / np.sqrt(len(d)))
    d2 = np.array([r[k]["acc"] - r["field_head_mean"]["acc"] for r in res["runs"]])
    summ[k]["diff_vs_field_head_mean"] = float(d2.mean())
    summ[k]["diff_vs_field_head_mean_se"] = float(d2.std(ddof=1) / np.sqrt(len(d2)))
res["summary"] = summ
jdump(res, out / "results.json")
print(json.dumps(summ, indent=1))
plt = plt_style()
fig, ax = plt.subplots(figsize=(8, 4))
v = [summ[k]["acc_weighted_mean"] for k in method_names]
ax.bar(range(7), v, color=[PAL["ink2"], PAL["blue"], PAL["aqua"], PAL["violet"], PAL["orange"], PAL["ink2"], PAL["green"]])
for i, x in enumerate(v):
    ax.text(i, x + 0.005, f"{x:.1%}", ha="center", fontsize=9)
ax.set_xticks(range(7), ["iNat probe\nframe", "iNat probe\nmean", "confidence-\nweighted", "learned\nattention", "set\ntransformer", "field head\nframe (control)", "field head\nmean (control)"], fontsize=7)
ax.set_ylim(0.6, 0.95)
ax.set_ylabel("accuracy on frames of multi-frame test sequences")
ax.set_title("Learned burst aggregators vs mean log-probability (camera-disjoint CV)")
fig.tight_layout()
savefig(fig, "exp14_sequence_model.png")
