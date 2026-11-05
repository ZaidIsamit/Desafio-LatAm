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
    keys = ("d", "p") if cfg["arch"] == "tcn" else ("d", "h", "p", "layers", "bidir")
    kw.update({k: cfg[k] for k in keys if cfg.get(k) is not None})
    return ARCHS[cfg["arch"]](n_features(cfg["groups"]), groups=cfg["groups"], **kw)


def train_model(Ps, Ms, y, cfg=None, seed: int = 0, verbose: bool = False) -> nn.Module:
    cfg = {**DEFAULT, **(cfg or {})}
    set_seed(seed)
    model = build(cfg)
    Xp, Xm = stack_fixed(Ps, Ms, cfg["T"])
    with torch.no_grad():
        model.norm.fit(frame_features(Xp, Xm, cfg["groups"]))
    ds = SeqDataset(Ps, Ms, y, cfg["T"], train=True, warp=cfg["warp"])
    g = torch.Generator(); g.manual_seed(seed)
    dl = torch.utils.data.DataLoader(ds, batch_size=cfg["bs"], shuffle=True, drop_last=True, generator=g)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"])
    steps = cfg["epochs"] * len(dl)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg["lr"], total_steps=steps, pct_start=0.15)
    t0 = time.time()
    for ep in range(cfg["epochs"]):
        model.train()
        tot = 0.0
        for P, M, yb in dl:
            pm = cfg["p_mirror"] + cfg["p_mirror_bi"] * torch.isin(yb, torch.tensor(BIMANUAL)).float()
            P, M = augment(P, M, pm, cfg["strength"], cfg["p_ghost"])
            if cfg["mixup"] > 0:
                lam = float(np.random.beta(cfg["mixup"], cfg["mixup"]))
                perm = torch.randperm(len(yb))
                x = model.features(P, M)
                x = lam * x + (1 - lam) * x[perm]
                out = model.head(model.encode(x))
                loss = lam * F.cross_entropy(out, yb, label_smoothing=cfg["ls"]) + \
                    (1 - lam) * F.cross_entropy(out, yb[perm], label_smoothing=cfg["ls"])
            else:
                out = model(P, M)
                loss = F.cross_entropy(out, yb, label_smoothing=cfg["ls"])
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
        for sd in seeds:
            m = train_model([Ps[i] for i in tr], [Ms[i] for i in tr], y[tr], cfg, seed=sd)
            pr = pr + predict_proba(m, [Ps[i] for i in va], [Ms[i] for i in va], cfg.get("T", 40))
        return pr / len(seeds)
    return fp
