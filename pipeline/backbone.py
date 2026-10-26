"""backbone.py -- load DINOv2 without needing github.com (vendored code), shared by 05/09/web app."""
import os
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent


def load_dinov2(name="dinov2_vits14", device="cpu"):
    """Local vendored code first (offline-safe); falls back to torch.hub only if the vendor dir is missing.
    Override with env DINOV2_DIR=/path/to/dinov2-repo."""
    local = Path(os.environ.get("DINOV2_DIR", HERE / "vendor" / "dinov2"))
    if (local / "hubconf.py").exists():
        model = torch.hub.load(str(local), name, source="local")
    else:
        model = torch.hub.load("facebookresearch/dinov2", name, trust_repo=True)
    model.eval().to(device)
    for p in model.parameters():
        p.requires_grad_(False)
    return model
