"""
finetune_gpu.py -- PLAN 5.1: fine-tune the last blocks of DINOv2 (frozen below) with STATION-DISJOINT validation / early stopping
==================================================================================================================================
Runs on GPU (fp16/bf16 autocast) or CPU (slow; the --smoke flag does a 1-minute CPU self-test). Data:
  --inat-dir   class-folder crops (default data/crops: the clean iNaturalist recipe)
  --field-manifest CSV (crop_path, station, species)  optional labelled FIELD crops; stations are split into train / val / TEST (30 % of stations held out and
                   NEVER used here -- same frozen split as phase4_run.py if --split-csv is given); validation = a disjoint group of non-test stations
Model: DINOv2 ViT-S/14 (or --backbone dinov2_vitb14 / dinov2_vitl14 on GPU), top --unfreeze-blocks transformer blocks + final norm trainable, linear head.
Loss: cross-entropy with label smoothing; AdamW (lr 1e-5 backbone / 1e-3 head), cosine schedule; augmentation = standard + partial-view views.
Early stopping on VALIDATION macro-F1 of the field val stations (or iNat val when no field data). Saves best checkpoint + metrics.json.
Typical GPU command (Kaggle/Colab T4, ~20 min):
  python experiments/finetune_gpu.py --epochs 8 --unfreeze-blocks 4 --batch-size 64 --field-manifest data/phase4/manifest.csv --split-csv experiments/phase4_kaziranga/split_<sha>.csv
Self-test on CPU:  python experiments/finetune_gpu.py --smoke
After training evaluate with the same phase4_run.py protocol by exporting features/predictions (the checkpoint's backbone replaces the frozen one).
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "pipeline"))
sys.path.insert(0, str(Path(__file__).parent))
from backbone import load_dinov2

ap = argparse.ArgumentParser()
ap.add_argument("--inat-dir", default=str(ROOT / "data/crops"))
ap.add_argument("--field-manifest", default=None)
ap.add_argument("--split-csv", default=None, help="station,split(test|pool) from phase4_run.py; test stations are never touched")
ap.add_argument("--backbone", default="dinov2_vits14")
ap.add_argument("--unfreeze-blocks", type=int, default=4)
ap.add_argument("--epochs", type=int, default=8)
ap.add_argument("--batch-size", type=int, default=64)
ap.add_argument("--lr-backbone", type=float, default=1e-5)
ap.add_argument("--lr-head", type=float, default=1e-3)
ap.add_argument("--out", default=str(ROOT / "experiments/finetune_out"))
ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--smoke", action="store_true", help="tiny CPU self-test")
a = ap.parse_args()
torch.manual_seed(a.seed)
np.random.seed(a.seed)
dev = "cuda" if torch.cuda.is_available() else "cpu"
from torchvision import transforms as T
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
tf_eval = T.Compose([T.Resize(257), T.CenterCrop(224), T.ToTensor(), T.Normalize(MEAN, STD)])
tf_tr = T.Compose([T.RandomResizedCrop(224, scale=(0.35, 1.0), ratio=(0.75, 1.33)), T.RandomHorizontalFlip(),
                   T.ColorJitter(0.3, 0.3, 0.3, 0.05), T.RandomGrayscale(0.1), T.ToTensor(), T.Normalize(MEAN, STD)])
IMG = {".jpg", ".jpeg", ".png"}
import yaml
classes = sorted(s["key"] for s in yaml.safe_load((ROOT / "pipeline/species.yaml").read_text())["species"] if s.get("tier", 1) in (1, 2))
cidx = {c: i for i, c in enumerate(classes)}
items = []                                  # (path, label, source, station)
for d in sorted(Path(a.inat_dir).iterdir()):
    if d.is_dir() and d.name in cidx:
        items += [(str(p), cidx[d.name], "inat", "") for p in sorted(d.rglob("*")) if p.suffix.lower() in IMG]
n_inat = len(items)
if a.field_manifest:
    import pandas as pd
    m = pd.read_csv(a.field_manifest, dtype=str).fillna("")
    m = m[m["species"].isin(cidx)]
    if a.split_csv:
        sp = pd.read_csv(a.split_csv, dtype=str)
        test = set(sp[sp["split"] == "test"]["station"])
        m = m[~m["station"].isin(test)]                         # TEST STATIONS NEVER LOADED
    sts = np.array(sorted(m["station"].unique()))
    rng = np.random.default_rng(a.seed)
    val_st = set(rng.choice(sts, size=max(1, int(0.2 * len(sts))), replace=False))
    for _, r in m.iterrows():
        items.append((r["crop_path"], cidx[r["species"]], "field_val" if r["station"] in val_st else "field_train", r["station"]))
if a.smoke:
    rng = np.random.default_rng(0)
    items = [items[i] for i in rng.choice(len(items), size=min(120, len(items)), replace=False)]
src = np.array([i[2] for i in items])
labels = np.array([i[1] for i in items])
tr_idx = np.where(src != "field_val")[0]
if (src == "field_val").any():
    va_idx = np.where(src == "field_val")[0]
else:                                                              # no field data: hold out 15 % of iNat (random; documented)
    perm = np.random.default_rng(a.seed).permutation(len(items))
    va_idx = perm[: max(8, int(0.15 * len(items)))]
    tr_idx = np.setdiff1d(np.arange(len(items)), va_idx)


class DS(Dataset):
    def __init__(self, idx, train):
        self.idx, self.train = idx, train

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, k):
        p, y, _, _ = items[self.idx[k]]
        img = Image.open(p).convert("RGB")
        return (tf_tr if self.train else tf_eval)(img), y


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.bb = load_dinov2(a.backbone, "cpu")
        for p_ in self.bb.parameters():
            p_.requires_grad_(False)
        blocks = list(self.bb.blocks)
        for blk in blocks[-a.unfreeze_blocks:]:
            for p_ in blk.parameters():
                p_.requires_grad_(True)
        for p_ in self.bb.norm.parameters():
            p_.requires_grad_(True)
        self.head = nn.Linear(self.bb.embed_dim, len(classes))

    def forward(self, x):
        return self.head(self.bb(x))


net = Net().to(dev)
bb_params = [p_ for p_ in net.bb.parameters() if p_.requires_grad]
opt = torch.optim.AdamW([{"params": bb_params, "lr": a.lr_backbone}, {"params": net.head.parameters(), "lr": a.lr_head}], weight_decay=0.05)
epochs = 1 if a.smoke else a.epochs
bs = 16 if a.smoke else a.batch_size
steps = epochs * max(1, len(tr_idx) // bs)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[a.lr_backbone, a.lr_head], total_steps=steps + 1)
crit = nn.CrossEntropyLoss(label_smoothing=0.1)
tl = DataLoader(DS(tr_idx, True), batch_size=bs, shuffle=True, num_workers=0 if a.smoke else 4, drop_last=len(tr_idx) > bs)
vl = DataLoader(DS(va_idx, False), batch_size=bs, num_workers=0 if a.smoke else 4)
use_amp = dev == "cuda"
scaler = torch.cuda.amp.GradScaler(enabled=use_amp)
out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)
best, hist = -1, []
t0 = time.time()
for ep in range(epochs):
    net.train()
    for x, y in tl:
        x, y = x.to(dev), y.to(dev)
        with torch.autocast(dev, enabled=use_amp):
            loss = crit(net(x), y)
        opt.zero_grad()
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        sched.step()
    net.eval()
    pr, gt = [], []
    with torch.no_grad():
        for x, y in vl:
            pr += net(x.to(dev)).argmax(1).cpu().tolist()
            gt += y.tolist()
    f1 = float(f1_score(gt, pr, average="macro", zero_division=0))
    acc = float((np.array(pr) == np.array(gt)).mean())
    hist.append({"epoch": ep, "val_macro_f1": f1, "val_acc": acc, "sec": round(time.time() - t0)})
    print(hist[-1], flush=True)
    if f1 > best:
        best = f1
        torch.save({"state": net.state_dict(), "classes": classes, "backbone": a.backbone}, out / "best.pt")
(out / "metrics.json").write_text(json.dumps({"args": vars(a), "n_train": int(len(tr_idx)), "n_val": int(len(va_idx)), "n_inat": n_inat,
                                              "val_is_field_stations": bool((src == "field_val").any()), "history": hist, "best_val_macro_f1": best}, indent=1))
print("done; best val macro-F1", best, "->", out)
