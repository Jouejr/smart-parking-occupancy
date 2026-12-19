"""Per-bay occupancy classifier: logistic regression on the bay measurements.

Two models are kept: one using all measurements, and one without the
background ones, for bays whose empty picture has not been learned yet (at the
start of a clip, or a bay that has been full since the camera was switched on).
Logistic regression is written out here (gradient descent on the log-loss) so
nothing beyond numpy is needed, and the weights are easy to read and save.
"""
import json

import numpy as np

from .features import FEATURES

NO_BG = [f for f in FEATURES if not f.startswith("bg_")]


class Logistic:
    def __init__(self, names):
        self.names = list(names)
        self.mu = self.sd = self.w = None
        self.b = 0.0

    def fit(self, X, y, l2=1e-3, iters=3000, lr=0.5):
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-6
        Z = (X - self.mu) / self.sd
        w, b = np.zeros(Z.shape[1]), 0.0
        pos = y.mean()
        sw = np.where(y > 0, 0.5 / max(pos, 1e-3), 0.5 / max(1 - pos, 1e-3))   # balance the classes
        for _ in range(iters):
            p = 1 / (1 + np.exp(-(Z @ w + b)))
            g = (p - y) * sw
            w -= lr * (Z.T @ g / len(y) + l2 * w)
            b -= lr * g.mean()
        self.w, self.b = w, float(b)
        return self

    def prob(self, X):
        Z = (X - self.mu) / self.sd
        return 1 / (1 + np.exp(-np.clip(Z @ self.w + self.b, -30, 30)))

    def to_json(self):
        return {"names": self.names, "mu": self.mu.tolist(), "sd": self.sd.tolist(),
                "w": self.w.tolist(), "b": self.b}

    @classmethod
    def from_json(cls, j):
        m = cls(j["names"])
        m.mu, m.sd, m.w, m.b = np.array(j["mu"]), np.array(j["sd"]), np.array(j["w"]), float(j["b"])
        return m


class OccupancyModel:
    """full: all measurements; no_bg: without background ones; feature subsets for ablations."""

    def __init__(self, full=None, no_bg=None, use=None):
        self.full, self.no_bg = full, no_bg
        self.use = use or FEATURES

    def fit(self, X, y, has_bg):
        idx_full = [FEATURES.index(f) for f in self.use]
        idx_nobg = [FEATURES.index(f) for f in self.use if f in NO_BG]
        self.full = Logistic([FEATURES[i] for i in idx_full]).fit(X[has_bg][:, idx_full], y[has_bg])
        if idx_nobg:
            self.no_bg = Logistic([FEATURES[i] for i in idx_nobg]).fit(X[:, idx_nobg], y)
        return self

    def prob(self, X, has_bg):
        p = np.full(len(X), 0.5)
        idx_full = [FEATURES.index(f) for f in self.full.names]
        if has_bg.any():
            p[has_bg] = self.full.prob(X[has_bg][:, idx_full])
        if (~has_bg).any():
            if self.no_bg is not None:
                idx = [FEATURES.index(f) for f in self.no_bg.names]
                p[~has_bg] = self.no_bg.prob(X[~has_bg][:, idx])
        return p

    def save(self, path):
        with open(path, "w") as f:
            json.dump({"full": self.full.to_json(), "no_bg": self.no_bg.to_json() if self.no_bg else None,
                       "use": self.use}, f, indent=1)

    @classmethod
    def load(cls, path):
        with open(path) as f:
            j = json.load(f)
        return cls(Logistic.from_json(j["full"]), Logistic.from_json(j["no_bg"]) if j["no_bg"] else None, j["use"])
