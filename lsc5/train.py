"""Entrenamiento, predicción y validación Leave-One-Signer-Out."""
from __future__ import annotations

import copy
import random
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

from .features import SeqDataset, augment, frame_features, n_features, stack_fixed
from .models import ARCHS

DEFAULT = dict(arch="gru", T=40, epochs=60, lr=2e-3, wd=0.05, bs=32, ls=0.1,
               p_mirror=0.0, p_mirror_bi=0.0, p_ghost=0.0, strength=1.0, mixup=0.0,
               groups=None, d=None, h=None, p=None, warp=0.0, layers=None, bidir=None)
# Recortes temporales deterministas para test-time augmentation (iguales para cada muestra)
TTA_CROPS = [(0.0, 1.0), (0.05, 1.0), (0.0, 0.95), (0.05, 0.95), (0.025, 0.975)]
BIMANUAL = (1, 3)  # sign_02 (Aromática) y sign_04 (Qué necesitas) se ejecutan con ambas manos


def set_seed(seed: int):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)


def build(cfg) -> nn.Module:
    kw = {"T": cfg["T"]} if cfg["arch"] == "convtr" else {}
    keys = ("d", "p") if cfg["arch"] == "tcn" else ("d", "h", "p", "layers", "bidir", "smooth")
    kw.update({k: cfg[k] for k in keys if cfg.get(k) is not None})
    return ARCHS[cfg["arch"]](n_features(cfg["groups"]), groups=cfg["groups"], **kw)


KD_SEED0 = 1000  # semillas de las redes profesoras (distintas de las de la alumna)


def teacher_cfg(cfg) -> dict:
    """Configuración de las profesoras: la de la alumna sin las claves kd*, con kd_teacher encima."""
    return {**{k: v for k, v in cfg.items() if not k.startswith("kd")}, **(cfg.get("kd_teacher") or {})}


def train_teachers(Ps, Ms, y, cfg) -> list[nn.Module] | None:
    """Destilación (cfg["kd"] = nº de profesoras): se entrenan con los MISMOS datos que la alumna."""
    n = int(cfg.get("kd") or 0)
    if n == 0:
        return None
    tc = teacher_cfg(cfg)
    return [train_model(Ps, Ms, y, tc, seed=KD_SEED0 + i) for i in range(n)]


def train_model(Ps, Ms, y, cfg=None, seed: int = 0, verbose: bool = False, teachers=None) -> nn.Module:
    """teachers: redes ya entrenadas cuyo promedio (suavizado con temperatura kd_T) se imita.

    Pérdida = (1 - kd_alpha) * CE(etiquetas) + kd_alpha * kd_T² * KL(profesoras || alumna). Las
    profesoras ven exactamente el mismo lote aumentado (y la misma mezcla de mixup) que la alumna.
    La alumna conserva la arquitectura y el costo de inferencia de una sola red.
    """
    cfg = {**DEFAULT, **(cfg or {})}
    kd_a, kd_t = float(cfg.get("kd_alpha", 0.5)), float(cfg.get("kd_T", 2.0))
    if teachers:
        for t in teachers:
            t.eval()
    set_seed(seed)
    model = build(cfg)
    Xp, Xm = stack_fixed(Ps, Ms, cfg["T"])
    with torch.no_grad():
        model.norm.fit(frame_features(Xp, Xm, cfg["groups"]))
    ds = SeqDataset(Ps, Ms, y, cfg["T"], train=True, warp=cfg["warp"])
    g = torch.Generator(); g.manual_seed(seed)
    # drop_last solo si queda al menos un lote completo (con conjuntos más chicos que el lote habría 0 pasos)
    dl = torch.utils.data.DataLoader(ds, batch_size=cfg["bs"], shuffle=True, drop_last=len(ds) > cfg["bs"],
                                     generator=g)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"])
    steps = cfg["epochs"] * len(dl)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg["lr"], total_steps=steps, pct_start=0.15)
    t0 = time.time()
    for ep in range(cfg["epochs"]):
        model.train()
        tot = 0.0
        for P, M, yb in dl:
            pm = cfg["p_mirror"] + cfg["p_mirror_bi"] * torch.isin(yb, torch.tensor(BIMANUAL)).float()
            P, M = augment(P, M, pm, cfg["strength"], cfg["p_ghost"], cfg.get("noise", 0.008),
                           cfg.get("p_drop", 0.15), cfg.get("drop_frac", 0.25))
            if cfg["mixup"] > 0:
                lam = float(np.random.beta(cfg["mixup"], cfg["mixup"]))
                perm = torch.randperm(len(yb))
                x = model.features(P, M)
                x = lam * x + (1 - lam) * x[perm]
                out = model.head(model.encode(x))
                loss = lam * F.cross_entropy(out, yb, label_smoothing=cfg["ls"]) + \
                    (1 - lam) * F.cross_entropy(out, yb[perm], label_smoothing=cfg["ls"])
                if teachers:
                    with torch.no_grad():  # misma mezcla, en el espacio de features de cada profesora
                        tl = []
                        for t in teachers:
                            xt = t.features(P, M)
                            tl.append(t.head(t.encode(lam * xt + (1 - lam) * xt[perm])))
            else:
                out = model(P, M)
                loss = F.cross_entropy(out, yb, label_smoothing=cfg["ls"])
                if teachers:
                    with torch.no_grad():
                        tl = [t(P, M) for t in teachers]
            if teachers:
                tp = torch.stack([torch.softmax(z / kd_t, -1) for z in tl]).mean(0)
                kd = F.kl_div(F.log_softmax(out / kd_t, -1), tp, reduction="batchmean") * kd_t ** 2
                loss = (1 - kd_a) * loss + kd_a * kd
            opt.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step()
            tot += loss.item()
        if verbose and (ep + 1) % 10 == 0:
            print(f"  ep {ep+1:3d} loss {tot/len(dl):.3f} ({time.time()-t0:.0f}s)")
    model.eval()
    return model


@torch.no_grad()
def predict_proba(model, Ps, Ms, T: int = 40, tta: bool = False) -> np.ndarray:
    """Probabilidades; con tta=True promedia sobre recortes temporales fijos (determinista)."""
    model.eval()
    out = 0.0
    crops = TTA_CROPS if tta else TTA_CROPS[:1]
    for s, e in crops:
        P, M = stack_fixed(Ps, Ms, T, s, e)
        out = out + torch.softmax(model(P, M), -1).numpy()
    return out / len(crops)


def metrics(y, pred) -> dict:
    return dict(acc=accuracy_score(y, pred), f1=f1_score(y, pred, average="macro"))


def loso(Ps, Ms, y, signers, fit_predict, verbose=True):
    """fit_predict(train_idx, val_idx) -> probas (len(val_idx), 5). Devuelve probas OOF y métricas."""
    y = np.asarray(y); signers = np.asarray(signers)
    oof = np.zeros((len(y), 5), dtype=np.float32)
    res = {}
    for s in sorted(set(signers)):
        va = np.flatnonzero(signers == s); tr = np.flatnonzero(signers != s)
        t0 = time.time()
        oof[va] = fit_predict(tr, va)
        res[s] = metrics(y[va], oof[va].argmax(1))
        if verbose:
            print(f"  val {s}: acc {res[s]['acc']:.4f} f1 {res[s]['f1']:.4f} ({time.time()-t0:.0f}s)")
    accs = [r["acc"] for r in res.values()]
    res["mean"] = dict(acc=float(np.mean(accs)), f1=float(np.mean([r["f1"] for r in res.values()])),
                       min_acc=float(np.min(accs)))
    if verbose:
        print(f"  MEAN acc {res['mean']['acc']:.4f} f1 {res['mean']['f1']:.4f} min {res['mean']['min_acc']:.4f}")
    return oof, res


def nn_fit_predict(Ps, Ms, y, cfg, seeds=(0,)):
    y = np.asarray(y)

    def fp(tr, va):
        pr = 0
        Pt, Mt = [Ps[i] for i in tr], [Ms[i] for i in tr]
        teachers = train_teachers(Pt, Mt, y[tr], cfg)
        for sd in seeds:
            m = train_model(Pt, Mt, y[tr], cfg, seed=sd, teachers=teachers)
            pr = pr + predict_proba(m, [Ps[i] for i in va], [Ms[i] for i in va], cfg.get("T", 40))
        return pr / len(seeds)
    return fp
