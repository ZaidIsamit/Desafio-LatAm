"""Baseline tabular: estadísticos temporales de las features por fotograma."""
from __future__ import annotations

import numpy as np
import torch
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .features import augment, frame_features, stack_fixed

BIMANUAL = (1, 3)  # sign_02 y sign_04 (mismo criterio que train.py)


def summarize(Ps, Ms, T: int = 30, segments: int = 3, groups=None) -> np.ndarray:
    P, M = stack_fixed(Ps, Ms, T)
    return summarize_tensor(P, M, segments, groups)


def summarize_tensor(P, M, segments: int = 3, groups=None) -> np.ndarray:
    """Igual que summarize, sobre tensores ya remuestreados (B,T,K,3)/(B,T,2)."""
    T = P.shape[1]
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
    if kind == "extratrees_tiny":
        return ExtraTreesClassifier(n_estimators=100, max_features=0.1, min_samples_leaf=3, n_jobs=-1, random_state=seed)
    if kind == "extratrees_small":
        return ExtraTreesClassifier(n_estimators=200, max_features=0.1, min_samples_leaf=2, n_jobs=-1, random_state=seed)
    if kind == "extratrees_f01":
        return ExtraTreesClassifier(n_estimators=1000, max_features=0.1, n_jobs=-1, random_state=seed)
    raise ValueError(kind)


def summarize_augmented(Ps, Ms, y, groups=None, n_aug: int = 0, seed: int = 0, T: int = 30):
    """Resumen de las muestras + n_aug copias aumentadas (sólo para ENTRENAR modelos tabulares).

    Mismas aumentaciones que la red: geometría, mano fantasma y espejo de señas bimanuales.
    """
    P, M = stack_fixed(Ps, Ms, T)
    y = np.asarray(y)
    X, Y = [summarize_tensor(P, M, 3, groups)], [y]
    np.random.seed(seed); torch.manual_seed(seed)
    for _ in range(n_aug):
        pm = 0.5 * torch.isin(torch.as_tensor(y), torch.tensor(BIMANUAL)).float()
        Pa, Ma = augment(P, M, pm, 1.0, 0.3)
        X.append(summarize_tensor(Pa, Ma, 3, groups)); Y.append(y)
    return np.concatenate(X), np.concatenate(Y)
