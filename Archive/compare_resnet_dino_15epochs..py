# compare_resnet_dino_15.py
# pip install torch torchvision timm pandas matplotlib

import torch, copy, time, math
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from timm import create_model
import matplotlib.pyplot as plt
import pandas as pd
from pathlib import Path

# -------- setup --------
device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
print("Using device:", device)

data_dir = "data"   # <-- path to your dataset with train/ and val/
epochs = 15
batch_size = 32
img_size = 224
lr = 5e-4
weight_decay = 1e-4

# -------- data --------
train_tf = transforms.Compose([
    transforms.RandomResizedCrop(img_size, scale=(0.7,1.0)),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize((0.485,0.456,0.406),(0.229,0.224,0.225)),
])
val_tf = transforms.Compose([
    transforms.Resize(int(img_size*1.15)),
    transforms.CenterCrop(img_size),
    transforms.ToTensor(),
    transforms.Normalize((0.485,0.456,0.406),(0.229,0.224,0.225)),
])

train_ds = datasets.ImageFolder(Path(data_dir)/"train", transform=train_tf)
val_ds   = datasets.ImageFolder(Path(data_dir)/"val",   transform=val_tf)
train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=4)
val_loader   = DataLoader(val_ds,   batch_size=batch_size, shuffle=False, num_workers=4)
num_classes = len(train_ds.classes)
print("Classes:", num_classes)

# -------- helpers --------
@torch.no_grad()
def evaluate(model, loader):
    model.eval()
    ce = nn.CrossEntropyLoss()
    tot, correct, loss_sum = 0,0,0
    for x,y in loader:
        x,y = x.to(device), y.to(device)
        logits = model(x)
        loss = ce(logits,y)
        loss_sum += loss.item()*y.size(0)
        correct += (logits.argmax(1)==y).sum().item()
        tot += y.size(0)
    return loss_sum/tot, 100*correct/tot

def train_model(model_name):
    print(f"\nTraining {model_name} ...")
    model = create_model(model_name, pretrained=True, num_classes=num_classes)
    model.to(device)

    opt = optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sch = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    ce = nn.CrossEntropyLoss()

    history = []
    best_acc = -math.inf
    best_state = copy.deepcopy(model.state_dict())

    for ep in range(1, epochs+1):
        model.train()
        tot, correct, loss_sum = 0,0,0
        t0 = time.time()
        for x,y in train_loader:
            x,y = x.to(device), y.to(device)
            opt.zero_grad()
            logits = model(x)
            loss = ce(logits,y)
            loss.backward()
            opt.step()
            loss_sum += loss.item()*y.size(0)
            correct += (logits.argmax(1)==y).sum().item()
            tot += y.size(0)
        train_loss = loss_sum/tot
        train_acc = 100*correct/tot

        val_loss, val_acc = evaluate(model,val_loader)
        sch.step()

        history.append({"epoch":ep,"train_loss":train_loss,"train_acc":train_acc,
                        "val_loss":val_loss,"val_acc":val_acc})

        if val_acc>best_acc:
            best_acc = val_acc
            best_state = copy.deepcopy(model.state_dict())

        print(f"[{model_name}] Epoch {ep:02d}/{epochs} "
              f"train_acc {train_acc:.1f}% val_acc {val_acc:.1f}%")

    model.load_state_dict(best_state)
    return pd.DataFrame(history)

# -------- run both --------
df_res = train_model("resnet50")
df_res["model"] = "ResNet50"

df_dino = train_model("vit_small_patch14_dinov2")
df_dino["model"] = "DINOv2-S/14"

all_df = pd.concat([df_res,df_dino],ignore_index=True)
all_df.to_csv("resnet_vs_dino.csv",index=False)
print("\nSaved results to resnet_vs_dino.csv")

# -------- bar graph --------
best_accs = all_df.groupby("model")["val_acc"].max()
plt.figure(figsize=(6,5))
best_accs.plot(kind="bar", color=["skyblue","salmon"])
plt.ylabel("Best Validation Accuracy (%)")
plt.title("ResNet50 vs DINOv2-S/14 (15 epochs)")
for i,v in enumerate(best_accs):
    plt.text(i, v+1, f"{v:.1f}%", ha="center")
plt.ylim(0,100)
plt.tight_layout()
plt.savefig("resnet_vs_dino.png")
plt.show()