"""
common.py -- shared helpers for the paper experiments (experiments/*.py)
======================================================================
* paths (data lives in <repo>/data, outside git)
* seeded, cached DINOv2 feature extraction (one pass per image set, ever)
* the baseline head (StandardScaler + MLP(256), as selected by 08) with exact
  logits, temperature scaling, and the metric helpers every experiment shares
* species -> genus -> family -> order taxonomy (taxonomy.json)

Nothing here writes into pipeline/ or overwrites existing metrics.
"""
import hashlib
import importlib.util
import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
EXP = ROOT / "experiments"
FEATS = DATA / "feats"
sys.path.insert(0, str(ROOT / "pipeline"))

IMG_EXTS = {".jpg", ".jpeg", ".png"}
BACKBONE = "dinov2_vits14"
SEED = 42


def seed_all(seed=SEED):
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# ----------------------------------------------------------------------
# pipeline modules (names start with a digit, so load by path)
# ----------------------------------------------------------------------
_adv = None


def adv():
    """pipeline/08_train_advanced.py as a module (transforms, backbone, heads)."""
    global _adv
    if _adv is None:
        spec = importlib.util.spec_from_file_location(
            "adv08", ROOT / "pipeline" / "08_train_advanced.py")
        _adv = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(_adv)
    return _adv


# ----------------------------------------------------------------------
# image listing + feature extraction (cached)
# ----------------------------------------------------------------------
def list_images(img_dir):
    """ImageFolder-compatible listing: sorted classes (non-empty), sorted files."""
    img_dir = Path(img_dir)
    classes, files, labels = [], [], []
    for d in sorted(p for p in img_dir.iterdir() if p.is_dir()):
        fs = sorted(p for p in d.rglob("*") if p.suffix.lower() in IMG_EXTS)
        if not fs:
            continue
        classes.append(d.name)
        files += [str(f) for f in fs]
        labels += [len(classes) - 1] * len(fs)
    return classes, files, np.array(labels, dtype=int)


class ImgDS:
    def __init__(self, files, tf, pre=None):
        self.files, self.tf, self.pre = files, tf, pre

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        from PIL import Image
        img = Image.open(self.files[i]).convert("RGB")
        if self.pre is not None:
            img = self.pre(self.files[i], img)
        return self.tf(img), i


def _device():
    import torch
    return "cuda" if torch.cuda.is_available() else "cpu"


def tf_partial(size=224):
    """Partial-view / degraded-crop augmentation (PLAN 2.5): field crops often show only a tail, leg or head, are blurred,
    dark or heavily compressed; iNaturalist photos are full-body and sharp."""
    import io
    import random as _r
    from PIL import Image
    from torchvision import transforms as T

    class DegradeJPEG:
        def __call__(self, img):
            if _r.random() < 0.5:
                b = io.BytesIO()
                img.save(b, "JPEG", quality=_r.randint(15, 60))
                b.seek(0)
                img = Image.open(b).convert("RGB")
            return img

    return T.Compose([
        T.RandomResizedCrop(size, scale=(0.15, 0.6), ratio=(0.5, 2.0)),      # sub-crop: part of the animal
        T.RandomHorizontalFlip(),
        T.RandomApply([T.ColorJitter(brightness=(0.25, 1.0), contrast=(0.4, 1.0), saturation=(0.0, 1.0))], p=0.7),  # dark / flat / grey
        T.RandomApply([T.GaussianBlur(7, sigma=(0.5, 3.0))], p=0.4),
        DegradeJPEG(),
        T.ToTensor(),
        T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])


_model_cache = {}


def get_backbone(name=BACKBONE):
    if name not in _model_cache:
        m, _ = adv().build_backbone(name, _device())
        _model_cache[name] = m
    return _model_cache[name]


def extract_features(files, tag, backbone=BACKBONE, kind="eval", pre=None,
                     batch=64, workers=3, cache_key=None, seed=SEED):
    """
    CLS features for `files` (list of paths). kind: eval | flip | aug.
    `pre(path, PIL)->PIL` lets experiments mask/alter pixels (background-only).
    Cached to data/feats/<backbone>__<tag>__<kind>.npz (+ a hash of the file
    list, so a changed folder recomputes instead of silently going stale).
    """
    import torch
    from torch.utils.data import DataLoader
    from tqdm import tqdm
    FEATS.mkdir(parents=True, exist_ok=True)
    h = hashlib.md5("|".join(files).encode()).hexdigest()[:10]
    fp = FEATS / f"{backbone}__{tag}__{kind}.npz"
    if fp.exists():
        d = np.load(fp, allow_pickle=True)
        if str(d["h"]) == h:
            return d["X"]
    a = adv()
    tf = {"eval": a.tf_eval(), "flip": a.tf_eval(flip=True),
          "aug": a.tf_train_aug(), "partial": tf_partial()}[kind]
    model = get_backbone(backbone)
    dev = _device()
    torch.manual_seed(seed)
    dl = DataLoader(ImgDS(files, tf, pre), batch_size=batch, shuffle=False,
                    num_workers=workers)
    out = np.zeros((len(files), 384 if "vits" in backbone else 768), np.float32)
    with torch.no_grad():
        for x, idx in tqdm(dl, desc=f"{tag}/{kind}", mininterval=30):
            out[idx.numpy()] = model(x.to(dev)).float().cpu().numpy()
    np.savez_compressed(fp, X=out, h=h)
    return out


# ----------------------------------------------------------------------
# heads with exact logits
# ----------------------------------------------------------------------
def softmax(z, axis=-1):
    z = z - z.max(axis=axis, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=axis, keepdims=True)


class MLPHead:
    """StandardScaler + MLP(256): the head 08 selected (alpha 1e-2, early stop).
    `logits` is the exact pre-softmax output (sklearn only exposes softmax)."""

    def __init__(self, seed=SEED, hidden=256, alpha=1e-2, max_iter=600):
        self.seed, self.hidden, self.alpha, self.max_iter = seed, hidden, alpha, max_iter

    def fit(self, X, y, n_classes):
        from sklearn.neural_network import MLPClassifier
        from sklearn.preprocessing import StandardScaler
        self.n_classes = n_classes
        self.scaler = StandardScaler().fit(X)
        self.mlp = MLPClassifier(hidden_layer_sizes=(self.hidden,),
                                 alpha=self.alpha, max_iter=self.max_iter,
                                 early_stopping=True, random_state=self.seed)
        self.mlp.fit(self.scaler.transform(X), y)
        return self

    def logits(self, X):
        S = self.scaler.transform(X)
        h = np.maximum(S @ self.mlp.coefs_[0] + self.mlp.intercepts_[0], 0)
        z = h @ self.mlp.coefs_[1] + self.mlp.intercepts_[1]
        full = np.full((len(X), self.n_classes), -30.0, np.float32)  # unseen classes
        full[:, self.mlp.classes_] = z
        return full

    def penultimate(self, X):
        S = self.scaler.transform(X)
        return np.maximum(S @ self.mlp.coefs_[0] + self.mlp.intercepts_[0], 0)


def fit_T(logits, y):
    from heads import fit_temperature
    return fit_temperature(logits, y)[0]


# ----------------------------------------------------------------------
# metrics
# ----------------------------------------------------------------------
def macro_f1(y, p, min_support=1, labels=None):
    """Macro-F1 over classes PRESENT in y with >= min_support examples
    (absent classes are not averaged in as zeros -- same rule as 05)."""
    from sklearn.metrics import f1_score
    y, p = np.asarray(y), np.asarray(p)
    labs = [c for c in np.unique(y) if (y == c).sum() >= min_support]
    if labels is not None:
        labs = [c for c in labs if c in set(labels)]
    if not labs:
        return float("nan")
    return float(f1_score(y, p, labels=labs, average="macro", zero_division=0))


def per_class_report(y, p, classes):
    from sklearn.metrics import precision_recall_fscore_support
    labs = sorted(set(np.asarray(y).tolist()))
    pr, rc, f1, sup = precision_recall_fscore_support(
        y, p, labels=labs, zero_division=0)
    return {classes[c]: {"precision": float(a), "recall": float(b),
                         "f1": float(c_), "support": int(s)}
            for c, a, b, c_, s in zip(labs, pr, rc, f1, sup)}


def cluster_bootstrap(stat_fn, groups, n_boot=1000, seed=SEED):
    """95% CI of stat_fn(idx) when resampling whole groups (e.g. locations)."""
    rng = np.random.default_rng(seed)
    groups = np.asarray(groups)
    ug = np.unique(groups)
    members = {g: np.where(groups == g)[0] for g in ug}
    vals = []
    for _ in range(n_boot):
        pick = rng.choice(ug, size=len(ug), replace=True)
        idx = np.concatenate([members[g] for g in pick])
        vals.append(stat_fn(idx))
    vals = np.array(vals)
    return [float(np.nanpercentile(vals, 2.5)), float(np.nanpercentile(vals, 97.5))]


# ----------------------------------------------------------------------
# taxonomy
# ----------------------------------------------------------------------
def load_taxonomy():
    """{species_key: {genus, family, order, scientific}} from taxonomy.json
    (built by exp05 from species.yaml + the iNaturalist taxa API)."""
    return json.loads((EXP / "taxonomy.json").read_text())


def jdump(obj, path):
    Path(path).write_text(json.dumps(obj, indent=2, default=lambda o: o.item()
                                     if hasattr(o, "item") else str(o)))


class Timer:
    def __enter__(self):
        self.t = time.time()
        return self

    def __exit__(self, *a):
        self.dt = time.time() - self.t


# ----------------------------------------------------------------------
# plotting: one house style, every figure saved at 300 dpi
# ----------------------------------------------------------------------
PAL = {"blue": "#2a78d6", "orange": "#eb6834", "aqua": "#1baf7a", "yellow": "#eda100",
       "magenta": "#e87ba4", "green": "#008300", "violet": "#6250d6", "red": "#e34948",
       "ink": "#0b0b0b", "ink2": "#52514e", "grid": "#e4e3df", "surface": "#fcfcfb"}


def plt_style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "figure.facecolor": PAL["surface"], "axes.facecolor": PAL["surface"],
        "savefig.facecolor": PAL["surface"], "axes.edgecolor": PAL["ink2"],
        "axes.labelcolor": PAL["ink"], "text.color": PAL["ink"],
        "xtick.color": PAL["ink2"], "ytick.color": PAL["ink2"],
        "axes.grid": True, "grid.color": PAL["grid"], "grid.linewidth": 0.6,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.axisbelow": True, "font.size": 9, "axes.titlesize": 10,
        "axes.titleweight": "bold", "legend.frameon": False, "lines.linewidth": 2,
    })
    return plt


def savefig(fig, name):
    p = EXP / name
    fig.savefig(p, dpi=300, bbox_inches="tight")
    return p


# ----------------------------------------------------------------------
# features cached by pipeline/08_train_advanced.py (shared, never recomputed)
# ----------------------------------------------------------------------
def load08(rel_dir, tag, backbone=BACKBONE):
    """08's cache key is md5('|'.join(data_dirs)+backbone+tag)[:12] with the
    directory string exactly as passed on its command line (e.g. '../data/crops')."""
    key = hashlib.md5((rel_dir + backbone + tag).encode()).hexdigest()[:12]
    fp = DATA / "feature_cache" / f"adv_{backbone}_{tag}_{key}.npz"
    d = np.load(fp, allow_pickle=True)
    return d["X"], d["y"], list(d["classes"])


def inat_split(y, seed=SEED):
    """Exactly the split 08 makes (stratified 70/15/15, seed 42)."""
    from sklearn.model_selection import train_test_split
    idx = np.arange(len(y))
    itr, itmp = train_test_split(idx, test_size=0.30, stratify=y, random_state=seed)
    ival, ite = train_test_split(itmp, test_size=0.5, stratify=y[itmp], random_state=seed)
    return itr, ival, ite


# ----------------------------------------------------------------------
# a trained 08 bundle, with exact logits
# ----------------------------------------------------------------------
class Bundle:
    """Wraps probe_*.joblib written by 08_train_advanced.py (MLP head)."""

    def __init__(self, path):
        import joblib
        b = joblib.load(path)
        self.b, self.scaler = b, b["scaler"]
        self.base, self.T = b["clf"].base, float(b["temperature"])
        self.classes = list(b["classes"])
        self.openset = b.get("openset")

    def std(self, X):
        return self.scaler.transform(X)

    def logits(self, X):
        m = self.base
        S = self.std(X)
        h = np.maximum(S @ m.coefs_[0] + m.intercepts_[0], 0)
        z = h @ m.coefs_[1] + m.intercepts_[1]
        full = np.full((len(X), len(self.classes)), -30.0, np.float32)
        full[:, np.asarray(m.classes_, int)] = z
        return full

    def probs(self, X, T=None):
        return softmax(self.logits(X) / (self.T if T is None else T))


# ----------------------------------------------------------------------
# LILA field sets (crops + metadata), features cached
# ----------------------------------------------------------------------
def lila_set(kind="eval", backbone=BACKBONE, flip=False):
    """kind='eval' (known roster species) or 'unknown' (non-roster species).
    Returns dict(files, name(class folder), meta(DataFrame aligned to files), X, Xf)."""
    import pandas as pd
    base = DATA / {"eval": "lila_eval", "unknown": "lila_unknown", "dense": "lila_dense"}[kind]
    classes, files, y = list_images(base / "crops")
    names = [classes[i] for i in y]
    if kind == "dense":                       # meta keyed by crop id (file stem)
        meta = pd.read_csv(base / "meta.csv").set_index("id")
        m = meta.loc[[Path(f).stem for f in files]].reset_index()
        m["file"] = [Path(f).name for f in files]
    else:
        meta = pd.read_csv(base / "meta.csv").set_index("file")
        m = meta.loc[[Path(f).name for f in files]].reset_index()
    m["class"] = names
    X = extract_features(files, f"lila_{kind}", backbone, "eval")
    out = dict(files=files, name=np.array(names), meta=m, X=X)
    if flip:
        out["Xf"] = extract_features(files, f"lila_{kind}", backbone, "flip")
    return out


def make_folds(kind, y, seq, loc, seed, k=5):
    """60/20/20 train/val/test index arrays. kind: random | sequence | location."""
    from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
    X0 = np.zeros((len(y), 1))
    if kind == "random":
        sp = StratifiedKFold(k, shuffle=True, random_state=seed).split(X0, y)
    else:
        g = seq if kind == "sequence" else loc
        sp = StratifiedGroupKFold(k, shuffle=True, random_state=seed).split(X0, y, g)
    parts = [t for _, t in sp]
    i = seed % k
    te, va = parts[i], parts[(i + 1) % k]
    tr = np.concatenate([parts[j] for j in range(k) if j not in (i, (i + 1) % k)])
    return tr, va, te
