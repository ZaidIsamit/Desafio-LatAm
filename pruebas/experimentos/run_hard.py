"""Validación exigente "entrena con 1 firmante, valida con los otros 2" (L1-in).

Con LOSO (2 firmantes -> 1) el ensamble ya llega al 100 % y no discrimina entre variantes.
Entrenar con una sola persona es mucho más difícil y sí permite comparar qué generaliza mejor
entre personas. Para cada configuración y semilla se guardan las probabilidades (3, N, 5): la
fila k corresponde al modelo entrenado sólo con el firmante k (NaN en sus propias muestras),
con y sin TTA.

Uso: python pruebas/experimentos/run_hard.py NOMBRE [NOMBRE ...]
"""
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from lsc5.data import cpu_threads, find_dataset, list_train, load_all  # noqa: E402
from lsc5.features import EXTRA_GROUPS, GROUPS  # noqa: E402
from lsc5.tabular import make_tabular, summarize  # noqa: E402
from lsc5.train import DEFAULT, predict_proba, train_model  # noqa: E402

torch.set_num_threads(cpu_threads())
OUT = ROOT / "pruebas" / "experimentos" / "hard"
OUT.mkdir(parents=True, exist_ok=True)
SIGNERS = ["M02", "M03", "M04"]

GHOST = dict(epochs=40, d=96, h=64, p=0.4, p_mirror_bi=0.5, p_ghost=0.3, arch="gru")
CONFIGS = {
    "gru_ghost":          dict(cfg=GHOST, seeds=(0, 1, 2)),
    "gru_ghost_mix":      dict(cfg={**GHOST, "mixup": 0.4}, seeds=(0, 1, 2)),
    "gru_ghost_warp":     dict(cfg={**GHOST, "warp": 0.3}, seeds=(0, 1, 2)),
    "gru_ghost_mix_warp": dict(cfg={**GHOST, "mixup": 0.4, "warp": 0.3}, seeds=(0, 1, 2)),
    "gru_ghost_strong":   dict(cfg={**GHOST, "strength": 1.5, "warp": 0.3}, seeds=(0, 1, 2)),
    "gru_ghost_60ep":     dict(cfg={**GHOST, "epochs": 60, "warp": 0.3}, seeds=(0, 1, 2)),
    "gru_mw_angles":      dict(cfg={**GHOST, "mixup": 0.4, "warp": 0.3, "groups": GROUPS + EXTRA_GROUPS}, seeds=(0, 1, 2)),
    "gru_mw_60ep":        dict(cfg={**GHOST, "mixup": 0.4, "warp": 0.3, "epochs": 60}, seeds=(0, 1, 2)),
    "gru_mw_strong":      dict(cfg={**GHOST, "mixup": 0.4, "warp": 0.3, "strength": 1.5}, seeds=(0, 1, 2)),
    # --- eficiencia (desempate por GFLOPs y parámetros) ---
    "gru_tiny":           dict(cfg={**GHOST, "mixup": 0.4, "warp": 0.3, "strength": 1.5, "d": 64, "h": 32}, seeds=(0, 1, 2)),
    "gru_T24":            dict(cfg={**GHOST, "mixup": 0.4, "warp": 0.3, "strength": 1.5, "T": 24}, seeds=(0, 1, 2)),
    "gru_tiny_T24":       dict(cfg={**GHOST, "mixup": 0.4, "warp": 0.3, "strength": 1.5, "d": 64, "h": 32, "T": 24}, seeds=(0, 1, 2)),
    "gru_l1":             dict(cfg={**GHOST, "mixup": 0.4, "warp": 0.3, "strength": 1.5, "layers": 1}, seeds=(0, 1, 2)),
    "gru_uni":            dict(cfg={**GHOST, "mixup": 0.4, "warp": 0.3, "strength": 1.5, "bidir": False}, seeds=(0, 1, 2)),
    "gru_T30":            dict(cfg={**GHOST, "mixup": 0.4, "warp": 0.3, "strength": 1.5, "T": 30}, seeds=(0, 1, 2)),
    "gru_l1_T30":         dict(cfg={**GHOST, "mixup": 0.4, "warp": 0.3, "strength": 1.5, "layers": 1, "T": 30}, seeds=(0, 1, 2)),
    # --- v6: poda guiada por el análisis fonológico ---
    "gru_l1_noface":      dict(cfg={**GHOST, "mixup": 0.4, "warp": 0.3, "strength": 1.5, "layers": 1,
                                    "groups": ["pose", "lh_pos", "lh_shape", "rh_pos", "rh_shape", "lh_dist", "rh_dist", "vel"]}, seeds=(0, 1, 2)),
    "gru_l1_d64":         dict(cfg={**GHOST, "mixup": 0.4, "warp": 0.3, "strength": 1.5, "layers": 1, "d": 64}, seeds=(0, 1, 2)),
    "gru_mw_strong2":     dict(cfg={**GHOST, "mixup": 0.4, "warp": 0.3, "strength": 2.0}, seeds=(0, 1, 2)),
    "tcn_mw":             dict(cfg={**GHOST, "arch": "tcn", "mixup": 0.4, "warp": 0.3}, seeds=(0, 1, 2)),
    "et":                 dict(tab="extratrees", seeds=(0,)),
    "et_f01":             dict(tab="extratrees_f01", seeds=(0, 1, 2)),
    "logreg":             dict(tab="logreg", seeds=(0,)),
}

if __name__ == "__main__":
    S = list_train(find_dataset()[0])
    y = np.array([s.label for s in S]); sg = np.array([s.signer for s in S])
    Ps, Ms, _ = load_all(S)
    for name in sys.argv[1:]:
        c = CONFIGS[name]
        for sd in c["seeds"]:
            f = OUT / f"{name}_s{sd}.npz"
            if f.exists():
                print("ya existe", f.name); continue
            t0 = time.time()
            pr = np.full((3, len(y), 5), np.nan, np.float32); pr_tta = pr.copy()
            for k, s in enumerate(SIGNERS):
                tr = np.flatnonzero(sg == s); va = np.flatnonzero(sg != s)
                if "tab" in c:
                    X = summarize(Ps, Ms)
                    m = make_tabular(c["tab"], seed=sd).fit(X[tr], y[tr])
                    pr[k, va] = pr_tta[k, va] = m.predict_proba(X[va])
                else:
                    m = train_model([Ps[i] for i in tr], [Ms[i] for i in tr], y[tr], {**DEFAULT, **c["cfg"]}, seed=sd)
                    Pv, Mv = [Ps[i] for i in va], [Ms[i] for i in va]
                    pr[k, va] = predict_proba(m, Pv, Mv)
                    pr_tta[k, va] = predict_proba(m, Pv, Mv, tta=True)
            np.savez(f, notta=pr, tta=pr_tta)
            acc = np.nanmean([(pr[k, sg != s].argmax(1) == y[sg != s]).mean() for k, s in enumerate(SIGNERS)])
            print(f"{name} s{sd}: acc L1-in {acc:.4f} ({time.time()-t0:.0f}s)", flush=True)
