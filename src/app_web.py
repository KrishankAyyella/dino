# src/app_web.py
import re
import subprocess
import sys
import time
from pathlib import Path

import streamlit as st
from PIL import Image

st.set_page_config(page_title="Assam Animals Predictor", layout="centered")

BASE = Path(__file__).resolve().parent          # .../Dino/src
PROJECT = BASE.parent                           # .../Dino
PREDICT = BASE / "predict.py"

DEFAULT_RUN = PROJECT / "pipeline" / "models"

# ---------- UI: header ----------
st.markdown(
    """
    <div style="text-align:center; margin-top:8px;">
      <div style="font-size:40px; font-weight:900;">Assam Animals</div>
      <div style="font-size:16px; opacity:0.8; margin-top:6px;">
        Drag & drop an image. Get the animal prediction instantly.
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

st.divider()

# ---------- Inputs ----------
run_dir = st.text_input("Run folder", value=str(DEFAULT_RUN))

uploaded = st.file_uploader(
    "Upload image",
    type=["jpg", "jpeg", "png", "webp"],
    label_visibility="collapsed",
)

def parse_topk(stdout: str):
    """
    Parses lines like:
      1. elephant: 0.761
      2. tiger: 0.179
    Returns list of (rank:int, label:str, pct:float)
    """
    preds = []
    for line in stdout.splitlines():
        m = re.match(r"^\s*(\d+)\.\s*([^:]+)\s*:\s*([0-9]*\.?[0-9]+)\s*$", line.strip())
        if m:
            rank = int(m.group(1))
            label = m.group(2).strip()
            prob = float(m.group(3))
            pct = prob * 100.0
            preds.append((rank, label, pct))
    preds.sort(key=lambda x: x[0])
    return preds

if uploaded:
    img = Image.open(uploaded).convert("RGB")
    st.image(img, width="stretch")

    if st.button("Predict", use_container_width=True):
        run_path = Path(run_dir)

        if not run_path.is_dir():
            st.error(f"Run folder is not a directory: {run_path}")
            st.stop()

        has_checkpoint = (run_path / "best_model.pth").exists()
        has_probe = any(run_path.glob("probe_*.joblib"))

        if not (has_checkpoint or has_probe):
            st.error(
                f"No supported model artifact found in: {run_path}. Expected either best_model.pth or probe_*.joblib"
            )
            st.stop()

        # Persist upload to avoid temp-path deletion issues
        upload_dir = BASE / "_uploads"
        upload_dir.mkdir(exist_ok=True)
        out_path = upload_dir / f"upload_{int(time.time())}.png"
        img.save(out_path)

        # predict.py expects: <RUN_DIR> <IMAGE_PATH>
        cmd = [sys.executable, str(PREDICT), str(run_path), str(out_path)]

        p = subprocess.run(
            cmd,
            cwd=str(PROJECT),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )

        preds = parse_topk(p.stdout)

        if not preds:
            st.error("Could not parse predictions from predict.py output.")
            st.text_area("Raw output", p.stdout, height=260)
            st.stop()

        top1 = preds[0]
        label_big = top1[1].upper()
        pct_big = top1[2]

        # ---------- Aesthetic result card ----------
        st.markdown(
            f"""
            <div style="
                margin-top:18px;
                padding:22px;
                border-radius:18px;
                border:1px solid rgba(0,0,0,0.08);
                background: linear-gradient(135deg, rgba(22,163,74,0.10), rgba(59,130,246,0.08));
                text-align:center;
            ">
              <div style="font-size:14px; letter-spacing:2px; opacity:0.75; font-weight:700;">
                PREDICTION
              </div>
              <div style="font-size:54px; font-weight:900; margin-top:8px;">
                {label_big}
              </div>
              <div style="font-size:32px; font-weight:800; margin-top:6px;">
                {pct_big:.1f}%
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown("<div style='height:14px;'></div>", unsafe_allow_html=True)

        # ---------- Top-K cards (percent) ----------
        st.markdown("#### Top matches")

        accent_colors = ["#16a34a", "#2563eb", "#9333ea", "#ea580c", "#dc2626"]
        cols = st.columns(min(5, len(preds)))

        for i, (rank, lbl, pct) in enumerate(preds[: len(cols)]):
            with cols[i]:
                color = accent_colors[i % len(accent_colors)]
                st.markdown(
                    f"""
                    <div style="
                        padding:16px;
                        border-radius:18px;
                        background:#ffffff;
                        border:2px solid {color};
                        box-shadow: 0 10px 26px rgba(0,0,0,0.08);
                        text-align:center;
                    ">
                      <div style="
                        font-size:12px;
                        font-weight:800;
                        letter-spacing:1px;
                        color:{color};
                      ">
                        #{rank}
                      </div>
                      <div style="
                        font-size:20px;
                        font-weight:900;
                        margin-top:6px;
                        color:#111827;
                      ">
                        {lbl.upper()}
                      </div>
                      <div style="
                        font-size:22px;
                        font-weight:900;
                        margin-top:6px;
                        color:{color};
                      ">
                        {pct:.1f}%
                      </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

        with st.expander("Show raw model output"):
            st.text(p.stdout)

else:
    st.info("Upload an image to get started.")