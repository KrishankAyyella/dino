
# Fast evaluation on a SMALL random subset per class (no retraining).
# Usage:
#   python quick_eval.py --val data/val --weights runs/short/best.pt --out runs/quick --max-per-class 20

import argparse, random, time
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
from PIL import Image
import pandas as pd
import numpy as np
from sklearn.metrics import confusion_matrix, classification_report
import matplotlib.pyplot as plt

IMG_EXTS = {".jpg",".jpeg",".png",".bmp",".webp"}

class SmallImageFolder(Dataset):
    """ImageFolder-like dataset that returns (image, label, path)."""
    def __init__(self, root, transform=None, max_per_class=None, seed=42):
        self.root = Path(root)
        self.transform = transform
        self.classes = sorted([d.name for d in self.root.iterdir() if d.is_dir()])
        # gather files per class
        rng = random.Random(seed)
        self.samples = []
        for ci, cname in enumerate(self.classes):
            files = [p for p in (self.root/cname).rglob("*") if p.suffix.lower() in IMG_EXTS]
            if max_per_class is not None:
                rng.shuffle(files)
                files = files[:max_per_class]
            self.samples += [(p, ci) for p in files]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        p, y = self.samples[idx]
        img = Image.open(p).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img, y, str(p)

def load_model(weights_path: str, num_classes: int):
    # Matches the simple ResNet18 head from earlier. Adjust if your head differs.
    m = models.resnet18(weights=None)
    in_f = m.fc.in_features
    m.fc = nn.Sequential(nn.Dropout(0.2), nn.Linear(in_f, num_classes))
    m.load_state_dict(torch.load(weights_path, map_location="cpu"))
    m.eval()
    return m

def plot_confusion(cm, labels, out_png):
    fig, ax = plt.subplots(figsize=(5,5))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(labels))); ax.set_yticks(range(len(labels)))
    ax.set_xticklabels([l.title() for l in labels], rotation=45, ha="right")
    ax.set_yticklabels([l.title() for l in labels])
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, int(cm[i, j]), ha="center", va="center", color="black")
    ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    plt.tight_layout(); plt.savefig(out_png, dpi=200); plt.close()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--val", required=True, help="validation folder with subfolders per class")
    ap.add_argument("--weights", required=True, help="model checkpoint (e.g., runs/short/best.pt)")
    ap.add_argument("--out", default="runs/quick", help="output directory")
    ap.add_argument("--img-size", type=int, default=224)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--max-per-class", type=int, default=20, help="limit images per class for speed")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    out_dir = Path(args.out); out_dir.mkdir(parents=True, exist_ok=True)

    tfm = transforms.Compose([
        transforms.Resize((args.img_size, args.img_size)),
        transforms.ToTensor()
    ])

    ds = SmallImageFolder(args.val, transform=tfm, max_per_class=args.max_per_class, seed=args.seed)
    classes = ds.classes
    if len(ds) == 0:
        raise SystemExit(f"No images found in {args.val}. Make sure it has subfolders per class.")

    dl = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=2)

    model = load_model(args.weights, num_classes=len(classes))

    all_true, all_pred, all_paths = [], [], []
    all_probs = []

    t0 = time.time()
    with torch.no_grad():
        for x, y, paths in dl:
            logits = model(x)                       # [B,C]
            prob = torch.softmax(logits, dim=1)     # [B,C]
            pred = prob.argmax(dim=1)               # [B]
            all_true += y.tolist()
            all_pred += pred.tolist()
            all_paths += list(paths)
            all_probs += prob.cpu().numpy().tolist()
    dt = time.time() - t0

    # Save predictions CSV
    prob_cols = {f"p_{classes[i]}": [row[i] for row in all_probs] for i in range(len(classes))}
    df = pd.DataFrame({
        "filename": all_paths,
        "true_idx": all_true,
        "true_label": [classes[i] for i in all_true],
        "pred_idx": all_pred,
        "pred_label": [classes[i] for i in all_pred],
        **prob_cols
    })
    csv_path = out_dir / "predictions_small.csv"
    df.to_csv(csv_path, index=False)

    # Confusion matrix + report
    cm = confusion_matrix(df["true_label"], df["pred_label"], labels=classes)
    plot_confusion(cm, classes, out_dir / "confusion_matrix_small.png")

    report = classification_report(df["true_label"], df["pred_label"], target_names=[c.title() for c in classes])
    with open(out_dir / "classification_report_small.txt", "w") as f:
        f.write(report)
        f.write(f"\nEvaluated {len(df)} images in {dt:.2f}s "
                f"(~{len(df)/max(dt,1e-6):.1f} img/s). max_per_class={args.max_per_class}\n")

    print(f"\nSaved:\n- {csv_path}\n- {out_dir/'confusion_matrix_small.png'}\n- {out_dir/'classification_report_small.txt'}")
    print(f"Evaluated {len(df)} images in {dt:.2f}s. Classes: {classes}")

if __name__ == "__main__":
    main()