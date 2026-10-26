"""
exp08b_compare.py -- Experiment 8: MegaDetector V5a vs V6 on blank frames and false positives
============================================================================================
Inputs: data/exp08/det_<model>_*.jsonl from exp08a_detect.py (conf >= 0.05) on one image list:
  * 764 BLANK frames   (LILA SWG/WCS, label 'empty' => no animal; any animal box is a false positive)
  * 587 ANIMAL-labelled frames (40 per roster species from data/lila_eval; sequence-level labels, so a few
    are truly empty -> 'detection rate' is a proxy for recall, same proxy for every detector)
Metrics at confidence thresholds {0.05..0.9}: blank false-positive rate (>=1 animal box), person/vehicle
boxes on blanks, animal-frame detection rate; detection rate at matched blank-FP rates (1 %, 5 %);
end-to-end species accuracy of the baseline probe when the crop comes from each detector (conf 0.2, best
animal box, 6 % margin); CPU seconds per image.
Licence note (see LOG.md): MegaDetector v5 weights are MIT-licensed; MDv6 YOLOv9/YOLOv10 weights were trained with
Ultralytics and are distributed under AGPL-3.0 (RT-DETR variant: Apache-2.0) -- check before commercial/hosted use.
Outputs: experiments/exp08_megadetector/results.json, experiments/exp08_megadetector.png
"""
import glob
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
from common import *  # noqa

seed_all()
out = EXP / "exp08_megadetector"
out.mkdir(exist_ok=True)
THR = [0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9]
NAMES = {"v5a": "MegaDetector v5a", "v6c": "MDv6 YOLOv9-c", "v6e": "MDv6 YOLOv9-e", "v6r": "MDv6 RT-DETR-c"}
dets = {}
for m in NAMES:
    fs = glob.glob(str(DATA / f"exp08/det_{m}_*.jsonl"))
    if fs:
        dets[m] = {}
        for f in fs:
            for line in open(f):
                j = json.loads(line)
                dets[m][j["file"]] = j
common = set.intersection(*[set(d) for d in dets.values()])
blank = sorted(p for p in common if "/lila_empty/" in p)
animal = sorted(p for p in common if "/lila_eval/" in p)
print({m: len(d) for m, d in dets.items()}, len(blank), len(animal))


def n_boxes(j, cat, thr):
    return sum(1 for d in j["detections"] if d["category"] == cat and d["conf"] >= thr)


res = {"n_blank": len(blank), "n_animal_frames": len(animal), "models": {}}
for m, d in dets.items():
    r = {"name": NAMES[m], "by_threshold": {}}
    for t in THR:
        r["by_threshold"][str(t)] = {
            "blank_fp_rate_animal_box": float(np.mean([n_boxes(d[p], "1", t) > 0 for p in blank])),
            "blank_fp_rate_person_or_vehicle": float(np.mean([n_boxes(d[p], "2", t) + n_boxes(d[p], "3", t) > 0
                                                              for p in blank])),
            "animal_frame_detection_rate": float(np.mean([n_boxes(d[p], "1", t) > 0 for p in animal])),
            "mean_animal_boxes_per_blank": float(np.mean([n_boxes(d[p], "1", t) for p in blank]))}
    # matched operating points
    ts = np.unique(np.r_[0.05, [x["conf"] for p in blank for x in d[p]["detections"] if x["category"] == "1"], 1.0])
    fp = np.array([np.mean([n_boxes(d[p], "1", t) > 0 for p in blank]) for t in ts])
    dr = np.array([np.mean([n_boxes(d[p], "1", t) > 0 for p in animal]) for t in ts])
    r["curve"] = {"blank_fp": fp.tolist(), "animal_det": dr.tolist(), "thr": ts.tolist()}
    for target in (0.01, 0.05):
        ok = np.where(fp <= target)[0]
        i = ok[0] if len(ok) else len(ts) - 1      # ts ascending -> fp descending; first t with fp<=target
        r[f"animal_detection_at_blank_fp<={target}"] = {"threshold": float(ts[i]), "blank_fp": float(fp[i]),
                                                       "animal_det": float(dr[i])}
    r["median_sec_per_image_contended_cpu"] = float(np.median([d[p]["sec"] for p in common]))
    res["models"][m] = r

# ---- end-to-end species accuracy from each detector's crops -----------------------
B = Bundle(EXP / "baseline/clean_mlp/probe_dinov2_vits14.joblib")
classes = B.classes
tmp = DATA / "exp08/crops"
for m, d in dets.items():
    files, ys = [], []
    for p in animal:
        an = [x for x in d[p]["detections"] if x["category"] == "1" and x["conf"] >= 0.2]
        if not an:
            continue
        x, y, w, h = max(an, key=lambda z: z["conf"])["bbox"]
        im = Image.open(p).convert("RGB")
        W, H = im.size
        mg = 0.06
        box = (max(0, (x - mg) * W), max(0, (y - mg) * H), min(W, (x + w + mg) * W), min(H, (y + h + mg) * H))
        if box[2] <= box[0] or box[3] <= box[1]:
            continue
        fp_ = tmp / m / Path(p).parent.name / Path(p).name
        fp_.parent.mkdir(parents=True, exist_ok=True)
        im.crop(box).save(fp_, quality=92)
        files.append(str(fp_))
        ys.append(classes.index(Path(p).parent.name))
    X = extract_features(files, f"exp08_{m}", BACKBONE, "eval")
    pred = B.logits(X).argmax(1)
    ys = np.array(ys)
    res["models"][m]["end_to_end"] = {"frames_with_detection": len(ys),
                                      "species_accuracy_on_detected": float((pred == ys).mean()),
                                      "species_correct_of_all_animal_frames": float((pred == ys).sum() / len(animal))}
    print(m, res["models"][m]["end_to_end"], flush=True)
jdump(res, out / "results.json")

# ---- figure ------------------------------------------------------------------------
plt = plt_style()
cols = {"v5a": PAL["blue"], "v6c": PAL["orange"], "v6e": PAL["aqua"], "v6r": PAL["violet"]}
fig, ax = plt.subplots(1, 3, figsize=(15, 4.4))
for m, r in res["models"].items():
    ax[0].plot(100 * np.array(r["curve"]["blank_fp"]), 100 * np.array(r["curve"]["animal_det"]),
               color=cols[m], label=r["name"])
    t = r["by_threshold"]["0.2"]
    ax[0].plot(100 * t["blank_fp_rate_animal_box"], 100 * t["animal_frame_detection_rate"], "o", color=cols[m])
ax[0].set_xlabel("blank frames with a false-positive animal box (%)")
ax[0].set_ylabel("animal-labelled frames with a detection (%)")
ax[0].set_title("Detector trade-off over all thresholds (dot: conf 0.2)")
ax[0].set_xlim(0, 30)
ax[0].legend(fontsize=8, loc="lower right")
ms = list(res["models"])
x = np.arange(len(ms))
for j, (k, lab, c) in enumerate((("blank_fp_rate_animal_box", "blank FP rate", PAL["red"]),
                                  ("animal_frame_detection_rate", "animal-frame detection rate", PAL["blue"]))):
    v = [res["models"][m]["by_threshold"]["0.2"][k] for m in ms]
    ax[1].bar(x + (j - 0.5) * 0.38, v, 0.36, color=c, label=lab)
    for xi, vi in zip(x + (j - 0.5) * 0.38, v):
        ax[1].text(xi, vi + 0.01, f"{vi:.0%}", ha="center", fontsize=8)
ax[1].set_xticks(x, [NAMES[m] for m in ms], fontsize=8)
ax[1].set_ylim(0, 1.05)
ax[1].set_title("At the pipeline threshold (conf 0.2)")
ax[1].legend(fontsize=8)
v = [res["models"][m]["end_to_end"]["species_correct_of_all_animal_frames"] for m in ms]
v2 = [res["models"][m]["end_to_end"]["species_accuracy_on_detected"] for m in ms]
ax[2].bar(x - 0.19, v2, 0.36, color=PAL["aqua"], label="accuracy on detected frames")
ax[2].bar(x + 0.19, v, 0.36, color=PAL["violet"], label="correct / all animal frames")
for xi, a, b in zip(x, v2, v):
    ax[2].text(xi - 0.19, a + 0.01, f"{a:.0%}", ha="center", fontsize=8)
    ax[2].text(xi + 0.19, b + 0.01, f"{b:.0%}", ha="center", fontsize=8)
ax[2].set_xticks(x, [NAMES[m] for m in ms], fontsize=8)
ax[2].set_ylim(0, 1.05)
ax[2].set_title("End-to-end species accuracy with each detector's crops")
ax[2].legend(fontsize=8, loc="lower right")
fig.tight_layout()
savefig(fig, "exp08_megadetector.png")
