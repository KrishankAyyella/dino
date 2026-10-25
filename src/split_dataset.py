import os, shutil, random, json
from pathlib import Path

print("DEBUG: starting split_dataset.py")
RANDOM_SEED = 42
SPLITS = {"train": 0.7, "val": 0.2, "test": 0.1}

def copy_subset(files, out_dir):
    out_dir.mkdir(parents=True, exist_ok=True)
    for f in files:
        shutil.copy2(f, out_dir / f.name)

def main():
    random.seed(RANDOM_SEED)
    raw_root = Path("data/raw/assam_animals")
    out_root = Path("data/splits")
    assert raw_root.exists(), f"Missing {raw_root}"

    # Gather class folders
    classes = [p.name for p in raw_root.iterdir() if p.is_dir()]
    assert classes, "No class folders found in assam_animals/"
    classes.sort()

    distro = {}
    for cls in classes:
        imgs = [p for p in (raw_root / cls).glob("*") if p.is_file()]
        imgs = [p for p in imgs if p.suffix.lower() in [".jpg",".jpeg",".png",".bmp",".webp"]]
        assert len(imgs) >= 30, f"Class '{cls}' seems too small ({len(imgs)} images). Add more before training."
        random.shuffle(imgs)

        n = len(imgs)
        n_train = int(n * SPLITS["train"])
        n_val   = int(n * SPLITS["val"])
        n_test  = n - n_train - n_val

        train_files = imgs[:n_train]
        val_files   = imgs[n_train:n_train+n_val]
        test_files  = imgs[n_train+n_val:]

        for split, files in [("train", train_files), ("val", val_files), ("test", test_files)]:
            copy_subset(files, out_root / split / cls)

        distro[cls] = {"total": n, "train": len(train_files), "val": len(val_files), "test": len(test_files)}

    (out_root / "split_manifest.json").write_text(json.dumps(distro, indent=2))
    print("✅ Split complete. Manifest saved to data/splits/split_manifest.json")
    print(json.dumps(distro, indent=2))

if __name__ == "__main__":
    print("DEBUG: entered __main__")
    try:
        main()
        print("DEBUG: main() finished successfully")
    except Exception as e:
        print("ERROR:", e)