"""
heads.py — classifier heads and post-hoc calibration / open-set utilities.
==========================================================================
Kept in their own module (rather than inside the training script) because
joblib pickles reference the defining module by name: the web app and the
prediction scripts must be able to import these classes to load a saved model.
"""

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.covariance import LedoitWolf


def _softmax(z, axis=-1):
    z = z - z.max(axis=axis, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=axis, keepdims=True)


class PrototypeClassifier(BaseEstimator, ClassifierMixin):
    """
    Nearest-class-mean in cosine space — one prototype vector per species.

    Why it's worth trying: with a strong frozen backbone, the class means are
    already well separated, and a prototype head has *even less* capacity to
    overfit than logistic regression (no learned weights at all, just averages).
    It also degrades gracefully when a class has very few examples, which
    matters for our data-poor species (pangolin, binturong).
    """

    def __init__(self, temperature=0.05):
        self.temperature = temperature

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        Xn = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-9)
        self.prototypes_ = np.stack(
            [Xn[y == c].mean(axis=0) for c in self.classes_])
        self.prototypes_ /= (
            np.linalg.norm(self.prototypes_, axis=1, keepdims=True) + 1e-9)
        return self

    def decision_function(self, X):
        Xn = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-9)
        return (Xn @ self.prototypes_.T) / self.temperature

    def predict_proba(self, X):
        return _softmax(self.decision_function(X), axis=1)

    def predict(self, X):
        return self.classes_[self.decision_function(X).argmax(axis=1)]


class CalibratedHead(BaseEstimator, ClassifierMixin):
    """
    Wraps a fitted classifier and divides its logits by a temperature T,
    learned on held-out data.

    Why this matters here: the deployed system abstains below a confidence
    threshold. If the raw scores are overconfident (they usually are), that
    threshold means nothing — "0.90 confident" might be right only 70% of the
    time. Temperature scaling makes the number honest without changing which
    class is predicted, so accuracy is untouched and only the confidence is
    corrected.
    """

    def __init__(self, base=None, temperature=1.0):
        self.base = base
        self.temperature = temperature

    # -- logits from whatever the base model offers -----------------------
    def _logits(self, X):
        if hasattr(self.base, "decision_function"):
            d = self.base.decision_function(X)
            if d.ndim == 1:                      # binary edge case
                d = np.column_stack([-d, d])
            return d
        return np.log(np.clip(self.base.predict_proba(X), 1e-12, None))

    def fit(self, X, y):
        self.classes_ = getattr(self.base, "classes_", np.unique(y))
        return self

    def predict_proba(self, X):
        return _softmax(self._logits(X) / self.temperature, axis=1)

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(axis=1)]


def fit_temperature(logits, y, grid=None):
    """Pick T minimising negative log-likelihood on validation data."""
    if grid is None:
        grid = np.concatenate([np.linspace(0.5, 3.0, 26), np.linspace(3.5, 10, 14)])
    best_T, best_nll = 1.0, np.inf
    for T in grid:
        p = _softmax(logits / T, axis=1)
        nll = -np.mean(np.log(np.clip(p[np.arange(len(y)), y], 1e-12, None)))
        if nll < best_nll:
            best_T, best_nll = float(T), nll
    return best_T, best_nll


def expected_calibration_error(probs, y, n_bins=15):
    """
    ECE: average gap between confidence and actual accuracy.
    0 = perfectly calibrated. Reported before/after temperature scaling.
    """
    conf = probs.max(axis=1)
    pred = probs.argmax(axis=1)
    correct = (pred == y).astype(float)
    edges = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.sum() == 0:
            continue
        ece += (m.mean()) * abs(correct[m].mean() - conf[m].mean())
    return float(ece)


class OpenSetDetector:
    """
    Flags inputs that don't resemble ANY training class — e.g. a pangolin, a
    bird, or a blurred branch reaching the classifier.

    A softmax threshold alone cannot do this: softmax is normalised over the
    known classes, so a completely unfamiliar animal can still produce a
    confident-looking score. Here we instead measure *distance in feature
    space* to the nearest class centre, using a Mahalanobis distance with a
    Ledoit-Wolf shrunk covariance (stable at 384 dimensions).

    The threshold is set at a percentile of training distances, so it means
    "further from every known species than X% of genuine training images".
    """

    def __init__(self, percentile=99.0):
        self.percentile = percentile

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        self.means_ = np.stack([X[y == c].mean(axis=0) for c in self.classes_])
        centred = np.concatenate([X[y == c] - self.means_[i]
                                  for i, c in enumerate(self.classes_)])
        self.precision_ = LedoitWolf().fit(centred).precision_
        self.threshold_ = float(np.percentile(self.distance(X), self.percentile))
        return self

    def distance(self, X):
        """Mahalanobis distance to the nearest class centroid."""
        out = np.empty((len(X), len(self.classes_)), dtype=np.float64)
        for i, mu in enumerate(self.means_):
            d = X - mu
            out[:, i] = np.einsum("ij,jk,ik->i", d, self.precision_, d)
        return np.sqrt(np.clip(out.min(axis=1), 0, None))

    def is_outlier(self, X):
        return self.distance(X) > self.threshold_
