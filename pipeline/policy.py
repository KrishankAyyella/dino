"""
policy.py -- post-processing policies for camera-trap predictions (pure numpy/pandas-free, unit-tested)
=====================================================================================================
Everything here operates on per-detection probability vectors, so it is independent of the backbone and is
covered by tests/test_policy.py.  Motivated by experiments/ (see LOG.md):

  * sequence averaging           burst frames are near-duplicates; averaging log-probs over a sequence gave
                                 +7.7 pt accuracy on field frames (exp09 P5)
  * species-at-camera records    per-frame argmax makes 72 % of species-at-camera records false; requiring
                                 confidence AND >= N sequences cuts that to ~5 % (exp09 P8)
  * target adaptation            re-standardise features AND re-estimate the class prior on UNLABELLED site images,
                                 always together (each alone hurts 3-5 pt, together +2 pt; exp09 P1/P2/b-c)
  * species-list prior           soft prior from a park checklist (+2 .. +9 pt with a correct list; exp09 P3)
  * higher-taxon answers         if the species is unclear but a genus/family/order holds most of the probability mass,
                                 answer at that level instead of guessing (exp05 motivation)
  * identifiability              rule-based flag for crops no classifier could label (empty-looking, tiny, saturated,
                                 near-black, blurred); ~23 % of field errors were such crops (exp09 audit).  The thresholds
                                 are defaults awaiting expert validation (PLAN.md 3.1 / 2.4).
"""
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


# ----------------------------------------------------------------------
# sequences
# ----------------------------------------------------------------------
def group_sequences(cameras, times, gap_seconds=60.0):
    """Sequence id per detection: same camera and consecutive timestamps no more than gap_seconds apart.
    cameras: list[str]; times: list[float seconds or None]. Frames with unknown time become singleton sequences."""
    n = len(cameras)
    seq = np.full(n, -1, dtype=int)
    nxt = 0
    by_cam = {}
    for i, (c, t) in enumerate(zip(cameras, times)):
        if t is None or (isinstance(t, float) and np.isnan(t)):
            seq[i] = nxt
            nxt += 1
        else:
            by_cam.setdefault(c, []).append((t, i))
    for c, items in by_cam.items():
        items.sort()
        prev_t = None
        for t, i in items:
            if prev_t is None or t - prev_t > gap_seconds:
                nxt += 1
            seq[i] = nxt
            prev_t = t
    # re-number compactly
    _, inv = np.unique(seq, return_inverse=True)
    return inv


def aggregate_sequences(probs, seq):
    """Mean log-probability per sequence, renormalised, broadcast back to every member. probs: (n, C)."""
    probs = np.asarray(probs, float)
    lp = np.log(probs + 1e-12)
    out = np.empty_like(probs)
    for s in np.unique(seq):
        m = seq == s
        q = np.exp(lp[m].mean(0))
        out[m] = q / q.sum()
    return out


# ----------------------------------------------------------------------
# label-free adaptation
# ----------------------------------------------------------------------
def em_prior(P, prior_source, iters=200, tol=1e-6):
    """Saerens-Latinne-Decaestecker EM: re-estimate the target class prior from unlabelled posteriors P (n, C)."""
    prior_source = np.asarray(prior_source, float)
    pi = prior_source.copy()
    for _ in range(iters):
        Q = P * (pi / prior_source)
        Q /= Q.sum(1, keepdims=True)
        new = Q.mean(0)
        if np.abs(new - pi).max() < tol:
            pi = new
            break
        pi = new
    return pi


def species_list_prior(classes, listed, strength=0.5):
    """Soft multiplier: listed species 1.0, others `strength` (0 = hard mask). Never hard-masks by default
    because a list with a few wrong entries still kept ~half of the gain while a missing species is fatal."""
    listed = {s.strip() for s in listed}
    return np.array([1.0 if c in listed else strength for c in classes], float)


# ----------------------------------------------------------------------
# taxonomy
# ----------------------------------------------------------------------
def load_taxonomy(path=None):
    return json.loads(Path(path or HERE / "taxonomy.json").read_text())


def best_taxon(probs, classes, tax, node_gate=0.8):
    """Lowest taxonomic node (genus, family, order) whose summed probability >= node_gate, containing the top-1 species.
    Returns (rank, name, mass) or (None, None, 0.0)."""
    probs = np.asarray(probs, float)
    top = int(probs.argmax())
    for rank in ("genus", "family", "order"):
        name = tax[classes[top]][rank]
        mass = float(sum(probs[j] for j, c in enumerate(classes) if tax[c][rank] == name))
        if mass >= node_gate:
            return rank, name, mass
    return None, None, 0.0


# ----------------------------------------------------------------------
# identifiability (rule-based; thresholds are defaults pending expert validation)
# ----------------------------------------------------------------------
def crop_quality(img):
    """PIL RGB crop -> dict of cheap quality measures."""
    a = np.asarray(img.convert("L"), dtype=np.float32)
    h, w = a.shape
    lap = 0.0
    if h >= 3 and w >= 3:
        l = (-4 * a[1:-1, 1:-1] + a[:-2, 1:-1] + a[2:, 1:-1] + a[1:-1, :-2] + a[1:-1, 2:])
        lap = float(l.var())
    return {"min_side_px": int(min(h, w)), "mean_lum": float(a.mean()), "std_lum": float(a.std()),
            "sat_frac": float((a >= 250).mean()), "dark_frac": float((a <= 8).mean()), "lap_var": lap}


def unidentifiable_reasons(q, det_conf=None, min_side=48, min_det_conf=0.30, max_sat=0.60, max_dark=0.90,
                           min_std=6.0, min_lap=3.0):
    """List of reasons a crop is hopeless (empty list = identifiable)."""
    r = []
    if q["min_side_px"] < min_side:
        r.append("tiny crop")
    if det_conf is not None and det_conf < min_det_conf:
        r.append("weak detection")
    if q["sat_frac"] > max_sat:
        r.append("over-exposed")
    if q["dark_frac"] > max_dark:
        r.append("near-black")
    if q["std_lum"] < min_std:
        r.append("no contrast")
    if q["lap_var"] < min_lap and q["std_lum"] < 20:
        r.append("blurred/flat")
    return r


# ----------------------------------------------------------------------
# status routing + species records
# ----------------------------------------------------------------------
def route(prob, classes, gate=0.55, unknown=False, reasons=(), tax=None, node_gate=0.8):
    """-> (status, label, confidence, note).
    status in {ok, higher_taxon, review, unknown, unidentifiable}."""
    prob = np.asarray(prob, float)
    k = int(prob.argmax())
    conf = float(prob[k])
    if reasons:
        return "unidentifiable", "", conf, "; ".join(reasons)
    if unknown:
        return "unknown", "", conf, "unlike any known species"
    if conf >= gate:
        return "ok", classes[k], conf, ""
    if tax is not None:
        rank, name, mass = best_taxon(prob, classes, tax, node_gate)
        if rank:
            return "higher_taxon", f"{rank}:{name}", mass, f"species unclear; {rank} mass {mass:.2f}"
    return "review", "", conf, "below confidence gate"


def species_records(rows, min_conf=0.9, min_sequences=2):
    """rows: dicts with camera, sequence, status, species, confidence. Returns {camera: {species: n_sequences}}
    keeping only species with a confident 'ok' detection in >= min_sequences distinct sequences."""
    seqs = {}
    for r in rows:
        if r["status"] != "ok" or r["confidence"] < min_conf:
            continue
        seqs.setdefault((r["camera"], r["species"]), set()).add(r["sequence"])
    out = {}
    for (cam, sp), s in seqs.items():
        if len(s) >= min_sequences:
            out.setdefault(cam, {})[sp] = len(s)
    return out
