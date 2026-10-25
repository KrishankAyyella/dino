from pathlib import Path
import random, shutil

SRC = Path("assam_animals")
DST = Path("data")
TRAIN = DST/"train"
VAL = DST/"val"
SPLIT = 0.8   # 80% train, 20% val
EXTS = {".jpg",".jpeg",".png",".bmp",".webp"}

random.seed(42)

for cdir in [d for d in SRC.iterdir() if d.is_dir()]:
    cname = cdir.name
    files = [p for p in cdir.rglob("*") if p.suffix.lower() in EXTS]
    random.shuffle(files)
    n_train = int(len(files)*SPLIT)
    train_files, val_files = files[:n_train], files[n_train:]

    out_tr, out_va = TRAIN/cname, VAL/cname
    out_tr.mkdir(parents=True, exist_ok=True)
    out_va.mkdir(parents=True, exist_ok=True)

    for p in train_files:
        shutil.copy2(p, out_tr/p.name)
    for p in val_files:
        shutil.copy2(p, out_va/p.name)

    print(f"{cname}: {len(train_files)} train, {len(val_files)} val")

print("✅ Done! Data split into data/train and data/val")