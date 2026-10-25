import os, json, time, math, csv
from pathlib import Path
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import models, transforms, datasets, utils
from sklearn.metrics import confusion_matrix, classification_report
import numpy as np
import matplotlib.pyplot as plt
import itertools
from collections import Counter
import pandas as pd

print("DEBUG: train_effnet.py starting...")

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
BATCH_SIZE = 32
EPOCHS = 30
LR = 3e-4
WEIGHT_DECAY = 1e-4
PATIENCE = 5  # early stopping
NUM_WORKERS = 4

def build_transforms(img_size=224):
    mean = [0.485, 0.456, 0.406]
    std  = [0.229, 0.224, 0.225]
    train_tfms = transforms.Compose([
        transforms.RandomResizedCrop(img_size, scale=(0.7, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(0.2,0.2,0.2,0.1),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])
    eval_tfms = transforms.Compose([
        transforms.Resize(int(img_size*1.14)),
        transforms.CenterCrop(img_size),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])
    return train_tfms, eval_tfms

def compute_class_weights(dataset):
    counts = Counter([y for _, y in dataset.samples])
    weights = []
    max_count = max(counts.values())
    for i in range(len(dataset.classes)):
        cls_count = counts.get(i, 1)
        weights.append(max_count / cls_count)
    return torch.tensor(weights, dtype=torch.float32)

def plot_curves(history, run_dir):
    epochs = [h["epoch"] for h in history]
    tr_loss = [h["train_loss"] for h in history]
    va_loss = [h["val_loss"] for h in history]
    tr_acc  = [h["train_acc"] for h in history]
    va_acc  = [h["val_acc"] for h in history]

    # Loss curves
    plt.figure(figsize=(8,5))
    plt.plot(epochs, tr_loss, label="Train Loss")
    plt.plot(epochs, va_loss, label="Val Loss")
    plt.xlabel("Epoch"); plt.ylabel("Loss"); plt.title("Loss Curves"); plt.legend()
    plt.tight_layout(); plt.savefig(run_dir / "train_val_curves_loss.png"); plt.close()

    # Accuracy curves
    plt.figure(figsize=(8,5))
    plt.plot(epochs, tr_acc, label="Train Acc")
    plt.plot(epochs, va_acc, label="Val Acc")
    plt.xlabel("Epoch"); plt.ylabel("Accuracy"); plt.title("Accuracy Curves"); plt.legend()
    plt.tight_layout(); plt.savefig(run_dir / "train_val_curves_acc.png"); plt.close()

def save_confusion_matrix(y_true, y_pred, classes, out_png):
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(classes))))
    plt.figure(figsize=(8,6))
    plt.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    plt.title("Confusion Matrix"); plt.colorbar()
    tick_marks = np.arange(len(classes))
    plt.xticks(tick_marks, classes, rotation=45, ha="right")
    plt.yticks(tick_marks, classes)

    thresh = cm.max() / 2.
    for i, j in itertools.product(range(cm.shape[0]), range(cm.shape[1])):
        plt.text(j, i, int(cm[i, j]),
                 horizontalalignment="center",
                 color="white" if cm[i, j] > thresh else "black", fontsize=9)
    plt.ylabel('True label'); plt.xlabel('Predicted label')
    plt.tight_layout(); plt.savefig(out_png); plt.close()

def evaluate(model, loader, device):
    model.eval()
    correct, total = 0, 0
    ys, ps = [], []
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            pred = logits.argmax(1)
            correct += (pred == y).sum().item()
            total += y.numel()
            ys.extend(y.tolist()); ps.extend(pred.tolist())
    return correct/total, ys, ps

def sample_prediction_grid(model, loader, class_names, device, out_png, n=16):
    model.eval()
    xs, ys, ps = [], [], []
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            logits = model(x)
            pred = logits.argmax(1).cpu()
            xs.append(x.cpu()); ys.append(y); ps.append(pred)
            if sum([len(t) for t in xs]) >= n: break
    xcat = torch.cat(xs)[:n]
    ycat = torch.cat(ys)[:n]
    pcat = torch.cat(ps)[:n]

    mean = torch.tensor([0.485, 0.456, 0.406]).view(3,1,1)
    std  = torch.tensor([0.229, 0.224, 0.225]).view(3,1,1)
    imgs = xcat*std + mean
    grid = utils.make_grid(imgs, nrow=int(math.sqrt(n)))
    npimg = grid.permute(1,2,0).numpy().clip(0,1)

    plt.figure(figsize=(8,8)); plt.imshow(npimg); plt.axis('off')
    plt.tight_layout(); plt.savefig(out_png); plt.close()

def main():
    run_dir = Path("outputs/runs") / time.strftime("%Y-%m-%d_%H-%M-%S")
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "notes.txt").write_text("EfficientNet-B0, transfer learning, cosine LR, AdamW")

    train_tfms, eval_tfms = build_transforms(224)
    ds_train = datasets.ImageFolder("data/splits/train", transform=train_tfms)
    ds_val   = datasets.ImageFolder("data/splits/val",   transform=eval_tfms)
    ds_test  = datasets.ImageFolder("data/splits/test",  transform=eval_tfms)

    class_names = ds_train.classes
    (run_dir / "class_index.json").write_text(json.dumps({i:c for i,c in enumerate(class_names)}, indent=2))

    class_weights = compute_class_weights(ds_train).to(DEVICE)

    dl_train = DataLoader(ds_train, batch_size=BATCH_SIZE, shuffle=True,
                          num_workers=NUM_WORKERS, pin_memory=True)
    dl_val   = DataLoader(ds_val, batch_size=BATCH_SIZE, shuffle=False,
                          num_workers=NUM_WORKERS, pin_memory=True)
    dl_test  = DataLoader(ds_test, batch_size=BATCH_SIZE, shuffle=False,
                          num_workers=NUM_WORKERS, pin_memory=True)

    # Model
    model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT)
    in_feats = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(in_feats, len(class_names))
    model.to(DEVICE)

    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

    scaler = torch.cuda.amp.GradScaler(enabled=(DEVICE=="cuda"))
    best_val = float("inf"); best_path = run_dir / "best_model.pth"
    patience, history = PATIENCE, []

    for epoch in range(1, EPOCHS+1):
        model.train()
        running_loss, correct, total = 0.0, 0, 0

        for x, y in dl_train:
            x, y = x.to(DEVICE), y.to(DEVICE)
            optimizer.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=(DEVICE=="cuda")):
                logits = model(x)
                loss = criterion(logits, y)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            running_loss += loss.item() * y.size(0)
            correct += (logits.argmax(1) == y).sum().item()
            total += y.numel()

        train_loss = running_loss / total
        train_acc  = correct / total

        val_acc, ys, ps = evaluate(model, dl_val, DEVICE)
        model.eval(); val_loss = 0.0; vtotal = 0
        with torch.no_grad():
            for x, y in dl_val:
                x, y = x.to(DEVICE), y.to(DEVICE)
                logits = model(x)
                loss = criterion(logits, y)
                val_loss += loss.item() * y.size(0)
                vtotal += y.numel()
        val_loss /= vtotal

        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss,
                        "train_acc": train_acc, "val_acc": val_acc})
        print(f"Epoch {epoch:02d} | TL {train_loss:.4f} | VL {val_loss:.4f} | TA {train_acc:.4f} | VA {val_acc:.4f}")

        if val_loss < best_val - 1e-4:
            best_val = val_loss
            torch.save({"model": model.state_dict(),
                        "class_names": class_names}, best_path)
            patience = PATIENCE
        else:
            patience -= 1
            if patience == 0:
                print("Early stopping.")
                break

        scheduler.step()

        csv_path = run_dir / "metrics.csv"
        write_header = not csv_path.exists()
        with csv_path.open("a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(history[-1].keys()))
            if write_header: writer.writeheader()
            writer.writerow(history[-1])

    plot_curves(history, run_dir)

    ckpt = torch.load(best_path, map_location=DEVICE)
    model.load_state_dict(ckpt["model"])

    test_acc, y_true, y_pred = evaluate(model, dl_test, DEVICE)
    print(f"✅ Test Accuracy: {test_acc:.4f}")
    save_confusion_matrix(y_true, y_pred, class_names, run_dir / "confusion_matrix.png")

    report = classification_report(y_true, y_pred, target_names=class_names, output_dict=True, zero_division=0)
    df = pd.DataFrame(report).transpose()
    df.to_csv(run_dir / "per_class_metrics.csv", index=True)

    sample_prediction_grid(model, dl_val, class_names, DEVICE, run_dir / "sample_preds.png")

    print(f"📦 Artifacts saved in: {run_dir}")

if __name__ == "__main__":
    main()
    print("DEBUG: entered main()")