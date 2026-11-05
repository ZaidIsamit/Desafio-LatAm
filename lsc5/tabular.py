"""Baseline tabular: estadísticos temporales de las features por fotograma."""
from __future__ import annotations

import numpy as np
import torch
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .features import frame_features, stack_fixed


def summarize(Ps, Ms, T: int = 30, segments: int = 3, groups=None) -> np.ndarray:
    P, M = stack_fixed(Ps, Ms, T)
    with torch.no_grad():
        X = frame_features(P, M, groups).numpy()  # (N,T,F)
    parts = [X.mean(1), X.std(1), X.min(1), X.max(1)]
    for seg in np.array_split(np.arange(T), segments):
        parts.append(X[:, seg].mean(1))
    return np.concatenate(parts, 1)


def make_tabular(kind: str = "logreg", seed: int = 0):
    if kind == "logreg":
        return make_pipeline(StandardScaler(), LogisticRegression(C=0.05, max_iter=3000))
    if kind == "extratrees":
        return ExtraTreesClassifier(n_estimators=600, max_features="sqrt", n_jobs=-1, random_state=seed)
    if kind == "extratrees_f01":
        return ExtraTreesClassifier(n_estimators=1000, max_features=0.1, n_jobs=-1, random_state=seed)
    raise ValueError(kind)
