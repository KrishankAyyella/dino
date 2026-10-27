"""End-to-end smoke test of 09_batch_predict.py on synthetic images (no MegaDetector, runs offline).
Skipped when the clean probe is not present (weights are git-ignored)."""
import csv
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
MODEL = next((p for p in (ROOT / "pipeline/models_clean_v2/probe_dinov2_vits14.joblib", ROOT / "pipeline/models_clean/probe_dinov2_vits14.joblib") if p.exists()), ROOT / "pipeline/models_clean/probe_dinov2_vits14.joblib")
pytestmark = pytest.mark.skipif(not MODEL.exists(), reason="clean probe weights not present")


def make_images(d, n=8):
    rng = np.random.default_rng(0)
    for cam in ("camA", "camB"):
        (d / cam).mkdir(parents=True)
        for i in range(n):
            arr = rng.integers(0, 256, (240, 320, 3), dtype=np.uint8)
            Image.fromarray(arr).save(d / cam / f"img_{i}.jpg", quality=90)
    (d / "camA" / "black.jpg").parent.mkdir(exist_ok=True)
    Image.fromarray(np.zeros((240, 320, 3), np.uint8)).save(d / "camA" / "black.jpg")


def run(args):
    r = subprocess.run([sys.executable, str(ROOT / "pipeline/09_batch_predict.py"), "--model", str(MODEL),
                        "--no-detect", "--quiet"] + args, capture_output=True, text=True, cwd=ROOT / "pipeline")
    assert r.returncode == 0, r.stderr[-1500:]
    return r


def read(path):
    return list(csv.DictReader(open(path)))


def test_batch_runs_and_flags_black_frame(tmp_path):
    make_images(tmp_path / "in")
    out = tmp_path / "o.csv"
    run(["--in", str(tmp_path / "in"), "--out", str(out)])
    rows = read(out)
    assert len(rows) == 17
    black = [r for r in rows if r["image"].endswith("black.jpg")][0]
    assert black["status"] == "unidentifiable"
    assert {"sequence", "camera"} <= set(rows[0])


def test_sequence_gap_groups_by_camera(tmp_path):
    make_images(tmp_path / "in")
    out, rec = tmp_path / "o.csv", tmp_path / "rec.csv"
    run(["--in", str(tmp_path / "in"), "--out", str(out), "--sequence-gap", "3600", "--records", str(rec),
         "--min-record-conf", "0.0", "--min-sequences", "1"])
    rows = read(out)
    seqs = {(r["camera"], r["sequence"]) for r in rows}
    assert len({s for _, s in seqs}) == 2          # one burst per camera folder (files written within the hour)
    # all frames of a sequence share one top-1 label (aggregation worked)
    for cam in ("camA", "camB"):
        labels = {r["species"] for r in rows if r["camera"] == cam and r["status"] == "ok"}
        assert len(labels) <= 1


def test_species_list_and_adapt_options_run(tmp_path):
    make_images(tmp_path / "in", n=30)
    lst = tmp_path / "list.txt"
    lst.write_text("tiger\nleopard\nnot_a_species\n")
    out = tmp_path / "o.csv"
    r = run(["--in", str(tmp_path / "in"), "--out", str(out), "--species-list", str(lst), "--adapt-unlabelled"])
    assert "not_a_species" in r.stdout
    assert len(read(out)) == 61
