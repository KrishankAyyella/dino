"""Unit tests for pipeline/policy.py (no model, no images, no network)."""
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))
import policy

CLASSES = ["tiger", "leopard", "sambar", "barking_deer", "elephant"]
TAX = policy.load_taxonomy()


def test_group_sequences_gap_and_cameras():
    cams = ["a", "a", "a", "b", "b", "a"]
    times = [0.0, 10.0, 200.0, 5.0, 8.0, 205.0]
    seq = policy.group_sequences(cams, times, gap_seconds=60)
    assert seq[0] == seq[1]                    # same camera, 10 s apart
    assert seq[1] != seq[2]                    # 190 s gap -> new sequence
    assert seq[2] == seq[5]                    # same camera, 5 s apart (out of order in the list)
    assert seq[3] == seq[4] and seq[3] != seq[0]   # other camera never merges


def test_unknown_time_is_singleton():
    seq = policy.group_sequences(["a", "a"], [None, float("nan")], 60)
    assert seq[0] != seq[1]


def test_aggregate_sequences_averages_logprobs():
    p = np.array([[0.9, 0.1], [0.4, 0.6], [0.5, 0.5]])
    seq = np.array([0, 0, 1])
    out = policy.aggregate_sequences(p, seq)
    assert np.allclose(out[0], out[1]) and np.allclose(out.sum(1), 1)
    assert out[0].argmax() == 0                # 0.9/0.1 and 0.4/0.6 -> geometric mean favours class 0
    assert np.allclose(out[2], [0.5, 0.5])


def test_burst_averaging_fixes_a_single_bad_frame():
    good = np.array([0.8, 0.1, 0.1])
    bad = np.array([0.1, 0.8, 0.1])
    P = np.stack([good, good, good, bad])
    out = policy.aggregate_sequences(P, np.zeros(4, int))
    assert (out.argmax(1) == 0).all()


def test_em_prior_recovers_shift():
    """Posteriors from a real (Gaussian) classifier trained under a uniform prior, applied to a shifted target."""
    rng = np.random.default_rng(0)
    C = 3
    mu = np.array([[0.0, 0.0], [2.0, 0.0], [0.0, 2.0]])
    true_pi = np.array([0.7, 0.2, 0.1])
    y = rng.choice(C, size=6000, p=true_pi)
    x = mu[y] + rng.normal(size=(6000, 2))
    ll = -0.5 * ((x[:, None, :] - mu[None]) ** 2).sum(-1)          # unit-variance Gaussians
    P = np.exp(ll - ll.max(1, keepdims=True))
    P /= P.sum(1, keepdims=True)                                   # posterior under the UNIFORM source prior
    est = policy.em_prior(P, np.full(C, 1 / C))
    assert np.abs(est - true_pi).max() < 0.05
    assert np.abs(P.mean(0) - true_pi).max() > np.abs(est - true_pi).max()     # better than naive averaging


def test_species_list_prior_soft_and_hard():
    soft = policy.species_list_prior(CLASSES, ["tiger", "sambar"], 0.5)
    assert soft.tolist() == [1.0, 0.5, 1.0, 0.5, 0.5]
    hard = policy.species_list_prior(CLASSES, ["tiger"], 0.0)
    assert hard.sum() == 1.0


def test_best_taxon_prefers_lowest_node():
    real = list(TAX)
    c = {k: i for i, k in enumerate(real)}
    p = np.full(len(real), 1e-4)
    p[c["sambar"]], p[c["barking_deer"]], p[c["hog_deer"]] = 0.40, 0.35, 0.20       # all Cervidae
    p /= p.sum()
    rank, name, mass = policy.best_taxon(p, real, TAX, node_gate=0.8)
    assert rank == "family" and name == "Cervidae" and mass >= 0.8


def test_route_statuses():
    real = list(TAX)
    p = np.full(len(real), 0.01)
    p[real.index("tiger")] = 0.9
    p /= p.sum()
    assert policy.route(p, real, gate=0.55)[0] == "ok"
    assert policy.route(p, real, gate=0.55, unknown=True)[0] == "unknown"
    assert policy.route(p, real, gate=0.55, reasons=["near-black"])[0] == "unidentifiable"
    flat = np.full(len(real), 1 / len(real))
    assert policy.route(flat, real, gate=0.55)[0] == "review"
    assert policy.route(flat, real, gate=0.55, tax=TAX, node_gate=0.8)[0] == "review"   # no node holds 80 %


def test_species_records_need_confidence_and_sequences():
    rows = [{"camera": "c1", "sequence": 1, "status": "ok", "species": "tiger", "confidence": 0.95},
            {"camera": "c1", "sequence": 2, "status": "ok", "species": "tiger", "confidence": 0.93},
            {"camera": "c1", "sequence": 3, "status": "ok", "species": "sambar", "confidence": 0.99},   # one sequence only
            {"camera": "c2", "sequence": 4, "status": "ok", "species": "tiger", "confidence": 0.5},
            {"camera": "c2", "sequence": 5, "status": "ok", "species": "tiger", "confidence": 0.6},
            {"camera": "c2", "sequence": 6, "status": "review", "species": "", "confidence": 0.99}]
    rec = policy.species_records(rows, min_conf=0.9, min_sequences=2)
    assert rec == {"c1": {"tiger": 2}}


def test_unidentifiable_rules():
    black = Image.fromarray(np.zeros((200, 200, 3), np.uint8))
    white = Image.fromarray(np.full((200, 200, 3), 255, np.uint8))
    rng = np.random.default_rng(1)
    texture = Image.fromarray(rng.integers(0, 256, (200, 200, 3), dtype=np.uint8))
    tiny = Image.fromarray(rng.integers(0, 256, (20, 20, 3), dtype=np.uint8))
    assert "near-black" in policy.unidentifiable_reasons(policy.crop_quality(black))
    assert "over-exposed" in policy.unidentifiable_reasons(policy.crop_quality(white))
    assert policy.unidentifiable_reasons(policy.crop_quality(texture), det_conf=0.9) == []
    assert "tiny crop" in policy.unidentifiable_reasons(policy.crop_quality(tiny))
    assert "weak detection" in policy.unidentifiable_reasons(policy.crop_quality(texture), det_conf=0.1)


def test_taxonomy_matches_roster():
    import yaml
    roster = {s["key"] for s in yaml.safe_load((Path(__file__).resolve().parents[1] / "pipeline/species.yaml").read_text())["species"]
              if s.get("tier", 1) in (1, 2)}
    assert roster == set(TAX)
    assert all(TAX[k]["order"] and TAX[k]["family"] and TAX[k]["genus"] for k in TAX)
