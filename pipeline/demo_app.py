"""
demo_app.py — NGO-facing demo (detect -> crop -> classify)
----------------------------------------------------------
This is the demo to show the Balipara Foundation.

Why this is different from src/app_web.py:
  The crops model was TRAINED on MegaDetector crops, so at inference it must
  ALSO be given a crop. Feeding it a whole photo is a train/inference mismatch
  -- that is precisely the "it guesses on bad pictures" failure. This app runs
  the real deployment pipeline end to end:

      upload -> MegaDetector finds the animal -> crop -> DINOv2 -> species

  It also shows the two behaviours an ecologist actually cares about:
    * "No animal detected" (blank-frame filtering -- 70-90% of real trap data)
    * "Uncertain, needs review" instead of a confident wrong guess

Run:
    cd pipeline
    source .venv/bin/activate
    pip install streamlit megadetector      # if not already
    streamlit run demo_app.py
"""

from pathlib import Path

import joblib
import numpy as np
import streamlit as st
import torch
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
DEFAULT_MODEL = HERE / "models_crops" / "probe_dinov2_vits14.joblib"
FALLBACK_MODEL = HERE / "models" / "probe_dinov2_vits14.joblib"

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

st.set_page_config(page_title="Kaziranga Mammal ID", layout="wide")


# ---------------- cached loaders ----------------
@st.cache_resource(show_spinner="Loading DINOv2 ...")
def load_backbone(name):
    device = ("mps" if torch.backends.mps.is_available()
              else "cuda" if torch.cuda.is_available() else "cpu")
    model = torch.hub.load("facebookresearch/dinov2", name, trust_repo=True)
    model.eval().to(device)
    for p in model.parameters():
        p.requires_grad_(False)
    return model, device


@st.cache_resource(show_spinner="Loading detector ...")
def load_detector():
    try:
        from megadetector.detection.run_detector import load_detector as _ld
        return _ld("MDV5A")
    except Exception as e:          # not installed -> graceful fallback
        return None


@st.cache_resource
def load_bundle(path):
    return joblib.load(path)


def transform(img, size=224):
    from torchvision import transforms
    tf = transforms.Compose([
        transforms.Resize(int(size * 1.15)),
        transforms.CenterCrop(size),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    return tf(img).unsqueeze(0)


def detect_animal(detector, img, conf=0.2):
    """Return (bbox_norm, confidence) of the best animal detection, or None."""
    res = detector.generate_detections_one_image(img, "demo",
                                                 detection_threshold=conf)
    animals = [d for d in res.get("detections", [])
               if d["category"] == "1" and d["conf"] >= conf]
    if not animals:
        return None, 0.0
    best = max(animals, key=lambda d: d["conf"])
    return best["bbox"], best["conf"]


def crop_from_bbox(img, bbox, margin=0.06):
    W, H = img.size
    x, y, w, h = bbox
    return img.crop((max(0, (x - margin) * W), max(0, (y - margin) * H),
                     min(W, (x + w + margin) * W), min(H, (y + h + margin) * H)))


def draw_box(img, bbox, label):
    out = img.copy()
    d = ImageDraw.Draw(out)
    W, H = out.size
    x, y, w, h = bbox
    box = [x * W, y * H, (x + w) * W, (y + h) * H]
    for i in range(4):          # thicker outline
        d.rectangle([box[0] - i, box[1] - i, box[2] + i, box[3] + i],
                    outline=(22, 163, 74))
    d.text((box[0] + 6, max(0, box[1] - 14)), label, fill=(22, 163, 74))
    return out


# ---------------- UI ----------------
st.markdown(
    "<h1 style='text-align:center;margin-bottom:0'>Kaziranga Mammal ID</h1>"
    "<p style='text-align:center;opacity:.75'>Detect &rarr; crop &rarr; classify "
    "&mdash; the real camera-trap pipeline</p>",
    unsafe_allow_html=True)

with st.sidebar:
    st.subheader("Settings")
    model_path = Path(st.text_input(
        "Model bundle",
        value=str(DEFAULT_MODEL if DEFAULT_MODEL.exists() else FALLBACK_MODEL)))
    use_detect = st.checkbox("Use MegaDetector (recommended)", value=True)
    det_conf = st.slider("Detection threshold", 0.05, 0.9, 0.20, 0.05)
    cls_conf = st.slider("Classification confidence gate", 0.0, 0.95, 0.55, 0.05)
    st.caption("Below the gate the system says **uncertain** and asks for human "
               "review instead of guessing.")

if not model_path.exists():
    st.error(f"Model not found: {model_path}")
    st.stop()

bundle = load_bundle(str(model_path))
classes = [str(c) for c in bundle["classes"]]
st.sidebar.success(f"{bundle['backbone']} · {len(classes)} species")

detector = load_detector() if use_detect else None
if use_detect and detector is None:
    st.sidebar.warning("MegaDetector not installed — running without detection. "
                       "`pip install megadetector` for the full pipeline.")

uploaded = st.file_uploader("Upload a camera-trap image",
                            type=["jpg", "jpeg", "png", "webp"])

if not uploaded:
    st.info("Upload an image to run the pipeline.")
    st.stop()

img = Image.open(uploaded).convert("RGB")
bbox, dconf = (None, 0.0)
if detector is not None:
    with st.spinner("Detecting animal ..."):
        bbox, dconf = detect_animal(detector, img, det_conf)

# --- blank-frame case: this is a FEATURE, show it proudly ---
if detector is not None and bbox is None:
    st.image(img, caption="Uploaded image", width="stretch")
    st.warning("**No animal detected — blank frame.**\n\n"
               "In real deployments 70–90% of camera-trap triggers are empty "
               "(wind, heat, moving grass). Filtering these automatically is "
               "the single biggest time-saver for field teams.")
    st.stop()

target = crop_from_bbox(img, bbox) if bbox is not None else img

# --- classify ---
model, device = load_backbone(bundle["backbone"])
with torch.no_grad():
    feat = model(transform(target).to(device)).float().cpu().numpy()
probs = bundle["clf"].predict_proba(bundle["scaler"].transform(feat))[0]
order = np.argsort(probs)[::-1]
top_label, top_p = classes[order[0]], float(probs[order[0]])

# --- display ---
c1, c2 = st.columns(2)
with c1:
    st.markdown("**1 · Detection**")
    st.image(draw_box(img, bbox, f"animal {dconf:.2f}") if bbox is not None else img,
             width="stretch")
with c2:
    st.markdown("**2 · Cropped input to classifier**")
    st.image(target, width="stretch")

st.markdown("**3 · Prediction**")
if top_p >= cls_conf:
    st.markdown(
        f"<div style='padding:20px;border-radius:16px;text-align:center;"
        f"background:linear-gradient(135deg,rgba(22,163,74,.12),rgba(59,130,246,.10))'>"
        f"<div style='font-size:13px;letter-spacing:2px;opacity:.7;font-weight:700'>PREDICTION</div>"
        f"<div style='font-size:46px;font-weight:900'>{top_label.replace('_',' ').upper()}</div>"
        f"<div style='font-size:26px;font-weight:800'>{top_p*100:.1f}%</div></div>",
        unsafe_allow_html=True)
else:
    st.warning(f"**Uncertain — flag for human review.** Best guess: "
               f"*{top_label.replace('_',' ')}* at {top_p*100:.1f}%, below the "
               f"{cls_conf*100:.0f}% gate. The system declines to guess rather "
               f"than log a wrong species.")

st.markdown("**Top 5**")
cols = st.columns(5)
for col, i in zip(cols, order[:5]):
    col.metric(classes[i].replace("_", " "), f"{probs[i]*100:.1f}%")

with st.expander("How this works"):
    st.markdown(
        "1. **MegaDetector** (Microsoft AI for Good) locates the animal and "
        "rejects blank frames.\n"
        "2. The crop is embedded by a **frozen DINOv2 ViT-S/14** — a "
        "self-supervised vision foundation model.\n"
        "3. A lightweight linear probe maps that embedding to one of "
        f"**{len(classes)} Kaziranga mammals**.\n\n"
        "Cropping before classifying stops the model reading the *background* "
        "instead of the animal, which is why it is robust on messy, real-world "
        "camera-trap frames.")
