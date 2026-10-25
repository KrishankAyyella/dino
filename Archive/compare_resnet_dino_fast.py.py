# compare_resnet_dino_fast.py
# Fast linear-probe comparison on ResNet50 vs DINOv2-S/14
# pip install torch torchvision timm pandas matplotlib

import time, math, copy
from pathlib import Path
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from timm import create_model
import pandas as pd
import matplotlib.pyplot as plt

# ---------- config (tweak if needed) ----------
DATA_DIR = "data"          # path with train/ and val/
IMG_SIZE = 224             # can drop to 192 if you want even faster
BATCH = 32                 # increase if you fit more in memory
WORKERS = 4
EPOCHS_HEAD = 15           # trains only the small linear head
LR = 1e-3
WEIGHT_DECAY = 0.0

MODELS = {
    "ResNet50": "resnet50",
    "DINOv2-S/14": "vit_small_patch14_dinov2",
}

device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
print("Device:", device)

# ---------- data ----------
train_tf = transforms.Compose([
    transforms.RandomResizedCrop(IMG_SIZE, scale=(0.75, 1.0)),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize((0.485,0.456,0.406),(0.229,0.224,0.225)),
])
val_tf = transforms.Compose([
    transforms.Resize(int(IMG_SIZE*1.15)),
    transforms.CenterCrop(IMG_SIZE),
    transforms.ToTensor(),
    transforms.Normalize((0.485,0.456,0.406),(0.229,0.224,0.225)),
])

train_ds = datasets.ImageFolder(Path(DATA_DIR)/"train", transform=train_tf)
val_ds   = datasets.ImageFolder(Path(DATA_DIR)/"val",   transform=val_tf)
num_classes = len(train_ds.classes)
print("Classes:", num_classes)

train_loader = DataLoader(train_ds, batch_size=BATCH, shuffle=True,  num_workers=WORKERS, pin_memory=True)
val_loader   = DataLoader(val_ds,   batch_size=BATCH, shuffle=False, num_workers=WORKERS, pin_memory=True)

# ---------- feature extractor ----------
@torch.no_grad()
def extract_features(backbone, loader):
    backbone.eval()
    feats_list, labels_list = [], []
    for x, y in loader:
        x = x.to(device)
        feat = backbone(x)   # [B, D]
        feats_list.append(feat.cpu())
        labels_list.append(y)
    return torch.cat(feats_list), torch.cat(labels_list)

def build_backbone(timm_name):
    """
    Return a feature extractor that outputs a 2D tensor [B, D] (no classifier).
    """
    # timm trick: num_classes=0 returns features (global pooled) for many models
    model = create_model(timm_name, pretrained=True, num_classes=0, global_pool="avg")
    model.to(device)
    return model

def train_linear_head(feats_tr, y_tr, feats_val, y_val, epochs=EPOCHS_HEAD):
    """
    Train a small linear classifier on top of frozen features.
    """
    in_dim = feats_tr.shape[1]
    head = nn.Linear(in_dim, num_classes).to(device)
    opt = optim.AdamW(head.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    ce = nn.CrossEntropyLoss()
    history = []

    tr = torch.utils.data.TensorDataset(feats_tr, y_tr)
    vl = torch.utils.data.TensorDataset(feats_val, y_val)
    tr_loader = DataLoader(tr, batch_size=256, shuffle=True)
    vl_loader = DataLoader(vl, batch_size=1024, shuffle=False)

    best_acc, best_state = -math.inf, copy.deepcopy(head.state_dict())

    for ep in range(1, epochs+1):
        head.train()
        tot, correct, loss_sum = 0, 0, 0.0
        for f, y in tr_loader:
            f, y = f.to(device), y.to(device)
            opt.zero_grad(set_to_none=True)
            logits = head(f)
            loss = ce(logits, y)
            loss.backward()
            opt.step()
            loss_sum += loss.item()*y.size(0)
            correct += (logits.argmax(1)==y).sum().item()
            tot += y.size(0)
        train_loss = loss_sum/tot
        train_acc = 100*correct/tot

        # validate
        head.eval()
        with torch.no_grad():
            tot, correct, loss_sum = 0, 0, 0.0
            for f, y in vl_loader:
                f, y = f.to(device), y.to(device)
                logits = head(f)
                loss = ce(logits, y)
                loss_sum += loss.item()*y.size(0)
                correct += (logits.argmax(1)==y).sum().item()
                tot += y.size(0)
            val_loss = loss_sum/tot
            val_acc = 100*correct/tot

        if val_acc > best_acc:
            best_acc = val_acc
            best_state = copy.deepcopy(head.state_dict())

        history.append({"epoch": ep, "train_loss": train_loss, "train_acc": train_acc,
                        "val_loss": val_loss, "val_acc": val_acc})
        print(f"  Head epoch {ep:02d}/{epochs} | train {train_acc:5.1f}% | val {val_acc:5.1f}%")

    head.load_state_dict(best_state)
    return pd.DataFrame(history), best_acc

all_rows = []
best = {}

for label, timm_name in MODELS.items():
    print(f"\n==> Extracting features with {label} ({timm_name})")
    t0 = time.time()
    backbone = build_backbone(timm_name)
    feats_tr, y_tr = extract_features(backbone, train_loader)
    feats_val, y_val = extract_features(backbone, val_loader)
    print(f"   Feature shapes: train {tuple(feats_tr.shape)}, val {tuple(feats_val.shape)} | took {time.time()-t0:.1f}s")

    print(f"==> Training linear head for {label}")
    df, best_acc = train_linear_head(feats_tr, y_tr, feats_val, y_val)
    df["model"] = label
    all_rows.append(df)
    best[label] = best_acc

# save CSV
out = pd.concat(all_rows, ignore_index=True)
out.to_csv("resnet_vs_dino_linearprobe_15e.csv", index=False)
print("\nSaved: resnet_vs_dino_linearprobe_15e.csv")
print("Best val acc:", best)

# bar graph
plt.figure(figsize=(6,5))
pd.Series(best).sort_index().plot(kind="bar")
plt.ylabel("Best Validation Accuracy (%)")
plt.title("Linear Probe: ResNet50 vs DINOv2-S/14 (15 epochs on head)")
for i,(k,v) in enumerate(sorted(best.items())):
    plt.text(i, v+1, f"{v:.1f}%", ha="center")
plt.ylim(0, 100)
plt.tight_layout()
plt.savefig("resnet_vs_dino_linearprobe_15e.png")
plt.show()