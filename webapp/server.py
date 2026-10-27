"""
Kaziranga Mammal ID — unified web application
=============================================
ONE app that replaces both the old Streamlit apps (src/app_web.py and
pipeline/demo_app.py). It serves a custom HTML/CSS/JS front-end (no Streamlit)
and exposes a small JSON API.

Why one app now:
  The two earlier apps differed only in whether MegaDetector ran before the
  classifier. That is a *setting*, not a separate product — so here it is a
  toggle, and the whole thing lives behind one polished UI.

Run:
    cd webapp
    pip install fastapi "uvicorn[standard]" python-multipart
    pip install megadetector          # optional but recommended
    python server.py
    # open http://127.0.0.1:8000

API:
    GET  /api/health   -> model + detector status
    POST /api/predict  -> multipart image; returns detection + top-k JSON
"""

import base64
import io
import json
import sys
from pathlib import Path

import numpy as np
import torch
import uvicorn
from fastapi import FastAPI, File, Form, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse
from PIL import Image

import joblib

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "pipeline"))   # for md_compat.py
# prefer the crops-trained model (best: 0.9507 macro-F1)
MODEL_CANDIDATES = [
    # best first: the clean probe (no augmentation-twin leak, no LILA in training) -- honest field accuracy ~73 %
    ROOT / "pipeline" / "models_clean_v2" / "probe_dinov2_vits14.joblib",   # + Asia-only data + partial-view augmentation (exp10)
    ROOT / "pipeline" / "models_clean" / "probe_dinov2_vits14.joblib",
    # legacy advanced model: calibration + open-set, but trained with infrared twins of test crops (inflated 92 %)
    ROOT / "pipeline" / "models_advanced" / "probe_dinov2_vits14.joblib",
    ROOT / "pipeline" / "models_crops" / "probe_dinov2_vits14.joblib",
    ROOT / "pipeline" / "models" / "probe_dinov2_vits14.joblib",
]

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

app = FastAPI(title="Kaziranga Mammal ID")

STATE = {"bundle": None, "backbone": None, "device": None,
         "detector": None, "model_path": None, "detector_ok": False}


# --------------------------------------------------------------------------
# model loading
# --------------------------------------------------------------------------
def pick_device():
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def load_everything():
    path = next((p for p in MODEL_CANDIDATES if p.exists()), None)
    if path is None:
        sys.exit(f"No model found. Looked in:\n  " +
                 "\n  ".join(str(p) for p in MODEL_CANDIDATES))
    bundle = joblib.load(path)
    device = pick_device()
    print(f"[init] model   : {path.name}  ({len(bundle['classes'])} classes)")
    print(f"[init] device  : {device}")

    from backbone import load_dinov2          # vendored DINOv2 code: works offline
    backbone = load_dinov2(bundle["backbone"], device)

    detector, ok = None, False
    try:
        from md_compat import load_megadetector   # handles layout + pkg_resources
        detector = load_megadetector("MDV5A")     # downloads weights on 1st run
        ok = True
        print("[init] detector: MegaDetector MDV5A ready")
    except Exception as e:
        # A silent failure here disables blank-frame rejection entirely and
        # looks like "the empty-frame feature is broken" — so be loud.
        print("\n" + "!" * 70)
        print("[init] detector: UNAVAILABLE — blank-frame rejection is OFF")
        print(f"       {type(e).__name__}: {e}")
        print("!" * 70 + "\n")

    STATE.update(bundle=bundle, backbone=backbone, device=device,
                 detector=detector, model_path=str(path), detector_ok=ok)


def preprocess(img, size=224):
    from torchvision import transforms
    tf = transforms.Compose([
        transforms.Resize(int(size * 1.15)),
        transforms.CenterCrop(size),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    return tf(img).unsqueeze(0)


def detect(img, conf):
    det = STATE["detector"]
    if det is None:
        return None, 0.0
    res = det.generate_detections_one_image(img, "web", detection_threshold=conf)
    animals = [d for d in res.get("detections", [])
               if d["category"] == "1" and d["conf"] >= conf]
    if not animals:
        return None, 0.0
    best = max(animals, key=lambda d: d["conf"])
    return best["bbox"], float(best["conf"])


def crop(img, bbox, margin=0.06):
    W, H = img.size
    x, y, w, h = bbox
    return img.crop((max(0, (x - margin) * W), max(0, (y - margin) * H),
                     min(W, (x + w + margin) * W), min(H, (y + h + margin) * H)))


def to_b64(img, max_side=560):
    im = img.copy()
    im.thumbnail((max_side, max_side))
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=88)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


# --------------------------------------------------------------------------
# routes
# --------------------------------------------------------------------------
@app.get("/", response_class=HTMLResponse)
def index():
    return (HERE / "index.html").read_text()


@app.get("/api/health")
def health():
    b = STATE["bundle"]
    return {
        "model": Path(STATE["model_path"]).parent.name + "/" +
                 Path(STATE["model_path"]).name,
        "backbone": b["backbone"],
        "classes": [str(c) for c in b["classes"]],
        "n_classes": len(b["classes"]),
        "device": STATE["device"],
        "detector": STATE["detector_ok"],
        "calibrated": b.get("temperature") is not None,
        "openset": b.get("openset") is not None,
        "head": b.get("head"),
    }


@app.post("/api/predict")
async def predict(file: UploadFile = File(...),
                  use_detector: str = Form("true"),
                  det_conf: float = Form(0.2),
                  cls_gate: float = Form(0.55)):
    raw = await file.read()
    try:
        img = Image.open(io.BytesIO(raw)).convert("RGB")
    except Exception:
        return JSONResponse({"error": "could not read image"}, status_code=400)

    want_det = str(use_detector).lower() == "true" and STATE["detector"] is not None
    bbox, dconf = detect(img, det_conf) if want_det else (None, 0.0)

    # blank frame — a first-class result, not an error
    if want_det and bbox is None:
        return {"status": "empty", "original": to_b64(img),
                "message": "No animal detected — blank frame."}

    target = crop(img, bbox) if bbox is not None else img
    with torch.no_grad():
        feat = STATE["backbone"](
            preprocess(target).to(STATE["device"])).float().cpu().numpy()

    b = STATE["bundle"]
    scaled = b["scaler"].transform(feat)
    probs = b["clf"].predict_proba(scaled)[0]
    classes = [str(c) for c in b["classes"]]
    order = np.argsort(probs)[::-1][:5]
    topk = [{"label": classes[i], "prob": float(probs[i])} for i in order]

    # Open-set check (advanced models only): is this unlike ANY known species?
    # A softmax score cannot answer that — it is normalised over known classes,
    # so an unfamiliar animal can still look confident.
    osd = b.get("openset")
    out_of_dist, od_dist, od_thresh = False, None, None
    if osd is not None:
        try:
            od_dist = float(osd.distance(scaled)[0])
            od_thresh = float(osd.threshold_)
            out_of_dist = od_dist > od_thresh
        except Exception:
            pass

    confident = topk[0]["prob"] >= cls_gate
    status = ("unknown" if out_of_dist
              else "ok" if confident else "uncertain")

    return {
        "status": status,
        "detected": bbox is not None,
        "bbox": list(bbox) if bbox is not None else None,
        "det_conf": dconf,
        "original": to_b64(img),
        "crop": to_b64(target),
        "topk": topk,
        "gate": cls_gate,
        "ood": {"flagged": out_of_dist, "distance": od_dist,
                "threshold": od_thresh} if osd is not None else None,
    }


if __name__ == "__main__":
    load_everything()
    print("\n  ➜  http://127.0.0.1:8000\n")
    uvicorn.run(app, host="127.0.0.1", port=8000, log_level="warning")
