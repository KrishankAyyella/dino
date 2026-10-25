import sys
from pathlib import Path

import joblib
import numpy as np
import torch
from PIL import Image
from torchvision import transforms, models

DEVICE = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")


def _image_transform():
    return transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])


def _predict_from_checkpoint(run: Path, img_path: str):
    ckpt_path = run / "best_model.pth"
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    ckpt = torch.load(ckpt_path, map_location=DEVICE)
    class_names = ckpt["class_names"]

    tfms = _image_transform()
    img = Image.open(img_path).convert("RGB")
    x = tfms(img).unsqueeze(0).to(DEVICE)

    model = models.efficientnet_b0()
    in_feats = model.classifier[1].in_features
    model.classifier[1] = torch.nn.Linear(in_feats, len(class_names))

    model.load_state_dict(ckpt["model"])
    model.to(DEVICE).eval()

    with torch.no_grad():
        logits = model(x)
        probs = torch.softmax(logits, dim=1)[0]

    topk = torch.topk(probs, k=min(5, len(class_names)))
    print("\nTop predictions:")
    for i in range(topk.indices.numel()):
        idx = topk.indices[i].item()
        print(f"{i+1}. {class_names[idx]}: {topk.values[i].item():.3f}")


@torch.no_grad()
def _predict_from_probe(run: Path, img_path: str):
    probe_files = sorted(run.glob("probe_*.joblib"))
    if not probe_files:
        raise FileNotFoundError(
            f"No model bundle found in {run}. Expected a probe_*.joblib file."
        )

    bundle = joblib.load(probe_files[0])
    classes = [str(name) for name in bundle["classes"]]
    backbone_name = bundle["backbone"]

    model = torch.hub.load("facebookresearch/dinov2", backbone_name, trust_repo=True)
    model.eval().to(DEVICE)
    for p in model.parameters():
        p.requires_grad_(False)

    tfms = _image_transform()
    img = Image.open(img_path).convert("RGB")
    x = tfms(img).unsqueeze(0).to(DEVICE)

    feat = model(x).float().cpu().numpy()
    feat_s = bundle["scaler"].transform(feat)
    probs = bundle["clf"].predict_proba(feat_s)[0]

    topk = np.argsort(probs)[::-1][: min(5, len(classes))]
    print("\nTop predictions:")
    for rank, idx in enumerate(topk, start=1):
        print(f"{rank}. {classes[idx]}: {probs[idx]:.3f}")


def main(run_dir, img_path):
    run = Path(run_dir)

    if not run.exists() or not run.is_dir():
        raise NotADirectoryError(f"Run dir is not a directory: {run}")

    if (run / "best_model.pth").exists():
        _predict_from_checkpoint(run, img_path)
        return

    if any(run.glob("probe_*.joblib")):
        _predict_from_probe(run, img_path)
        return

    raise FileNotFoundError(
        f"No supported prediction artifact found in {run}. Expected best_model.pth or probe_*.joblib."
    )


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print("Usage: python predict.py <RUN_DIR> <IMAGE_PATH>")
        sys.exit(1)

    main(sys.argv[1], sys.argv[2])