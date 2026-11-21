"""Análisis del modelo con validación LOSO (sólo datos de entrenamiento).

1. Parámetros fonológicos de la LSC: ¿qué información usa el modelo para cada seña?
   Se mide la caída de acierto al desordenar entre muestras (permutación) cada grupo de
   features, agrupados según los parámetros clásicos de las lenguas de señas:
   configuración, orientación, ubicación, movimiento y rasgos no manuales.
2. Robustez: acierto bajo perturbaciones realistas de los landmarks crudos
   (pérdida de detección de manos, ruido, velocidad de ejecución, inclinación de cámara).
"""
from __future__ import annotations

import json
import pickle
from pathlib import Path

import numpy as np
import torch

from .data import (ASPECT, CLASSES, FACE_SL, LH_SL, POSE_SL, RH_SL, load_all, preprocess)
from .ensemble import fit_members
from .features import EXTRA_GROUPS, GROUPS, feature_groups, frame_features, stack_fixed
from .tabular import summarize_tensor
from .train import DEFAULT, build

SIGNERS = ["M02", "M03", "M04"]

# Parámetros fonológicos -> (grupos de features, columnas extra dentro de *_angles)
PHONO = {
    "Configuración (forma de la mano)": ["lh_shape", "rh_shape", "lh_angles:conf", "rh_angles:conf"],
    "Orientación de la palma": ["lh_angles:orient", "rh_angles:orient"],
    "Ubicación (dónde se hace)": ["pose", "lh_pos", "rh_pos", "lh_dist", "rh_dist"],
    "Movimiento": ["vel"],
    "Rasgos no manuales (rostro)": ["face_abs", "face_local"],
    "Presencia de manos": ["mask"],
}


def group_columns(groups) -> dict:
    """Índices de columna de cada grupo dentro del vector de features por fotograma."""
    G = feature_groups(torch.zeros(1, 2, 85, 3), torch.ones(1, 2, 2))
    cols, off = {}, 0
    for g in groups:
        n = G[g].shape[-1]
        cols[g] = np.arange(off, off + n)
        if g.endswith("_angles"):  # 19 de configuración + 3 de normal de la palma
            cols[g + ":conf"] = np.arange(off, off + 19)
            cols[g + ":orient"] = np.arange(off + 19, off + 22)
        off += n
    return cols


def param_columns(groups) -> dict:
    gc = group_columns(groups)
    out = {}
    for name, parts in PHONO.items():
        idx = [gc[p] for p in parts if p in gc]
        out[name] = np.concatenate(idx) if idx else np.array([], int)
    return out


def fit_fold_models(Ps, Ms, y, signers, members, root: Path):
    """Entrena los miembros del modelo final dejando fuera a cada firmante (LOSO)."""
    for s in SIGNERS:
        tr = np.flatnonzero(signers != s)
        fit_members([Ps[i] for i in tr], [Ms[i] for i in tr], y[tr], members, root / s, verbose=False)


def _load_members(d: Path):
    members = json.loads((d / "members.json").read_text())
    out = []
    for m in members:
        sd = m["seeds"][0]
        f = d / f"{m['name']}_s{sd}"
        if m["kind"] == "nn":
            cfg = {**DEFAULT, **m["cfg"]}
            net = build(cfg)
            net.load_state_dict(torch.load(f.with_suffix(".pt"), weights_only=True))
            net.eval()
            out.append(("nn", m, net, cfg))
        else:
            with open(f.with_suffix(".pkl"), "rb") as fh:
                out.append(("tab", m, pickle.load(fh), None))
    return out


@torch.no_grad()
def predict_with_permutation(models, Ps, Ms, param=None, rng=None):
    """Probabilidades del ensamble; si param (parámetro fonológico) se indica, desordena entre
    muestras las columnas de ese parámetro según los grupos de features de cada modelo."""
    probs = []
    for kind, mem, model, cfg in models:
        if kind == "nn":
            P, M = stack_fixed(Ps, Ms, cfg["T"])
            groups = cfg["groups"] or GROUPS
            X = frame_features(P, M, groups)
            cols = param_columns(groups)[param] if param else None
            if cols is not None and len(cols):
                X[:, :, cols] = X[rng.permutation(len(X))][:, :, cols]
            probs.append(torch.softmax(model.head(model.encode(model.norm(X))), -1).numpy())
        else:
            P, M = stack_fixed(Ps, Ms, 30)
            groups = mem.get("groups") or GROUPS
            X = summarize_tensor(P, M, 3, groups)
            cols = param_columns(groups)[param] if param else None
            if cols is not None and len(cols):
                F = X.shape[1] // 7
                full = np.concatenate([cols + k * F for k in range(7)])
                X[:, full] = X[rng.permutation(len(X))][:, full]
            probs.append(model.predict_proba(X))
    return np.mean(probs, 0)


def phonological_importance(Ps, Ms, y, signers, root: Path, repeats: int = 5, seed: int = 0) -> dict:
    """Caída de recall por seña (puntos porcentuales) al desordenar cada parámetro fonológico."""
    rng = np.random.default_rng(seed)
    base = np.zeros(len(y)); drops = {p: np.zeros((repeats, len(y))) for p in PHONO}
    for s in SIGNERS:
        va = np.flatnonzero(signers == s)
        models = _load_members(root / s)
        Pv, Mv = [Ps[i] for i in va], [Ms[i] for i in va]
        base[va] = predict_with_permutation(models, Pv, Mv).argmax(1) == y[va]
        for p in PHONO:
            for r in range(repeats):
                pred = predict_with_permutation(models, Pv, Mv, p, rng).argmax(1)
                drops[p][r, va] = pred == y[va]
    out = {}
    for p in PHONO:
        acc_perm = drops[p].mean(0)
        out[p] = {CLASSES[c]: float(100 * (base[y == c].mean() - acc_perm[y == c].mean())) for c in range(5)}
        out[p]["Todas"] = float(100 * (base.mean() - acc_perm.mean()))
    return out


# ------------------------------------------------------------------------------------
# Robustez: perturbaciones sobre los landmarks CRUDOS (antes del preprocesamiento)
# ------------------------------------------------------------------------------------
def _xy_views(raw):
    """Vistas (x, y) de todos los puntos del vector crudo (pose con 4 valores, el resto con 3)."""
    T = len(raw)
    pose = raw[:, POSE_SL].reshape(T, 33, 4)
    rest = raw[:, FACE_SL.start:].reshape(T, -1, 3)
    return pose, rest


def perturb(raw: np.ndarray, kind: str, level: float, rng) -> np.ndarray:
    raw = raw.copy()
    T = len(raw)
    if kind == "manos_perdidas":  # fracción de fotogramas sin detección de cada mano
        for sl in (LH_SL, RH_SL):
            drop = rng.random(T) < level
            raw[drop, sl] = 0
    elif kind == "ruido":  # desvío del ruido gaussiano, en fracción del ancho de imagen
        pose, rest = _xy_views(raw)
        for a in (pose, rest):
            present = np.abs(a).sum(-1) > 0
            a[..., :2] += rng.normal(0, level, a[..., :2].shape) * present[..., None]
    elif kind == "velocidad":  # factor de velocidad de ejecución (2 = el doble de rápido)
        n = max(8, int(round(T / level)))
        idx = np.clip(np.round(np.linspace(0, T - 1, n)).astype(int), 0, T - 1)
        raw = raw[idx]
    elif kind == "rotacion":  # inclinación de la cámara en grados (alrededor del centro)
        th = np.radians(level)
        pose, rest = _xy_views(raw)
        for a in (pose, rest):
            present = np.abs(a).sum(-1) > 0
            x = (a[..., 0] - 0.5) * ASPECT; yy = a[..., 1] - 0.5
            xr = x * np.cos(th) - yy * np.sin(th); yr = x * np.sin(th) + yy * np.cos(th)
            a[..., 0] = np.where(present, xr / ASPECT + 0.5, a[..., 0])
            a[..., 1] = np.where(present, yr + 0.5, a[..., 1])
    return raw


ROBUSTNESS = {
    "manos_perdidas": [0.0, 0.1, 0.2, 0.3, 0.4, 0.5],
    "ruido": [0.0, 0.002, 0.005, 0.01, 0.02],
    "velocidad": [0.5, 0.75, 1.0, 1.5, 2.0],
    "rotacion": [0.0, 5.0, 10.0, 15.0, 20.0],
}


def robustness(samples, y, signers, root: Path, seed: int = 0, metodo: str = "muneca") -> dict:
    rng = np.random.default_rng(seed)
    raws = [np.load(s.path, allow_pickle=False).astype(np.float32) for s in samples]
    out = {}
    for kind, levels in ROBUSTNESS.items():
        out[kind] = {}
        for lv in levels:
            correct = np.zeros(len(y))
            for s in SIGNERS:
                va = np.flatnonzero(signers == s)
                models = _load_members(root / s)
                pre = [preprocess(perturb(raws[i], kind, lv, rng), metodo=metodo) for i in va]
                pr = predict_with_permutation(models, [p[0] for p in pre], [p[1] for p in pre])
                correct[va] = pr.argmax(1) == y[va]
            out[kind][str(lv)] = float(100 * correct.mean())
    return out
