import os
os.environ.setdefault("MPLBACKEND", "Agg")  # headless plotting on mac
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

from pathlib import Path
import torch, pandas as pd, matplotlib.pyplot as plt
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models

TRAIN="data/train"
VAL  ="data/val"
OUT  = Path("runs/short")

def acc(logits,y): return (logits.argmax(1)==y).float().mean().item()

def main():
    OUT.mkdir(parents=True, exist_ok=True)

    tf_tr = transforms.Compose([
        transforms.Resize((224,224)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.ColorJitter(0.15,0.15,0.15,0.05),
        transforms.ToTensor()
    ])
    tf_va = transforms.Compose([
        transforms.Resize((224,224)),
        transforms.ToTensor()
    ])

    tr_ds = datasets.ImageFolder(TRAIN, transform=tf_tr)
    va_ds = datasets.ImageFolder(VAL,   transform=tf_va)
    classes = tr_ds.classes; ncls=len(classes)

    # 🔒 spawn-safe: workers = 0
    tr_ld = DataLoader(tr_ds, batch_size=16, shuffle=True,  num_workers=0)
    va_ld = DataLoader(va_ds, batch_size=16, shuffle=False, num_workers=0)

    # Device: prefer Apple Metal if available
    if torch.backends.mps.is_available():
        device = torch.device("mps")
        print("Using device: MPS")
    else:
        device = torch.device("cpu")
        print("Using device: CPU")

    # ResNet18 head-only
    m = models.resnet18(weights=None)
    for p in m.parameters(): p.requires_grad=False
    m.fc = nn.Sequential(nn.Dropout(0.2), nn.Linear(m.fc.in_features, ncls))
    for p in m.fc.parameters(): p.requires_grad=True
    m.to(device)

    crit = nn.CrossEntropyLoss()
    opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=1e-3, weight_decay=1e-4)

    rows=[]; best=0.0
    for epoch in range(1,4):  # 3 epochs
        # train
        m.train(); tl=ta=n=0
        for x,y in tr_ld:
            x,y = x.to(device), y.to(device)
            opt.zero_grad()
            z = m(x); loss = crit(z,y); loss.backward(); opt.step()
            b = x.size(0); n+=b; tl+=loss.item()*b; ta+=acc(z,y)*b
        tl/=n; ta/=n

        # val
        m.eval(); vl=va=N=0
        with torch.no_grad():
            for x,y in va_ld:
                x,y = x.to(device), y.to(device)
                z = m(x); loss = crit(z,y)
                b = x.size(0); N+=b; vl+=loss.item()*b; va+=acc(z,y)*b
        vl/=N; va/=N

        rows.append(dict(epoch=epoch, train_loss=tl, val_loss=vl, train_acc=ta, val_acc=va))
        print(f"[{epoch}] tl={tl:.4f} va={vl:.4f} ta={ta:.3f} va={va:.3f}")
        if va > best + 1e-4:
            best = va
            torch.save(m.state_dict(), OUT/"best.pt")

    import pandas as pd
    df = pd.DataFrame(rows); df.to_csv(OUT/"metrics.csv", index=False)
    plt.figure(); plt.plot(df.epoch, df.train_loss, label="train_loss"); plt.plot(df.epoch, df.val_loss, label="val_loss")
    plt.legend(); plt.tight_layout(); plt.savefig(OUT/"loss_curve.png", dpi=200); plt.close()
    plt.figure(); plt.plot(df.epoch, df.train_acc, label="train_acc"); plt.plot(df.epoch, df.val_acc, label="val_acc")
    plt.legend(); plt.tight_layout(); plt.savefig(OUT/"acc_curve.png", dpi=200); plt.close()
    print("✅ Saved checkpoint at", (OUT/"best.pt").resolve())

if __name__ == "__main__":
    main()
