"""Candidata v3: entrena con los 3 firmantes públicos y escribe en outputs/v3/ (no toca la v2).

Elegida con la validación exigente (entrena con 1 firmante, valida con 2) y confirmada en LOSO:
  v2: 98,71 % exigente / 99,82 % LOSO      v3: 99,07 % exigente / 99,91 % LOSO
Uso: python train_v3.py
"""
import time

import numpy as np
import torch

from lsc5.data import list_train, load_all
from lsc5.ensemble import fit_members, predict_test, write_submission
from lsc5.features import EXTRA_GROUPS, GROUPS
from train_final import OUT, TEST, TRAIN

OUT_V3 = OUT / "v3"
MODELS_V3 = OUT_V3 / "models"
GHOST = dict(epochs=40, p=0.4, p_mirror_bi=0.5, p_ghost=0.3, d=96)
MEMBERS = [
    dict(name="gru_strong", kind="nn",
         cfg=dict(arch="gru", h=64, mixup=0.4, warp=0.3, strength=1.5, **GHOST), seeds=[0, 1, 2], weight=1.0),
    dict(name="extratrees_aug", kind="tab", tab="extratrees_f01", groups=GROUPS + EXTRA_GROUPS, aug=4,
         seeds=[0, 1, 2], weight=1.0),
]

if __name__ == "__main__":
    torch.set_num_threads(8)
    t0 = time.time()
    S = list_train(TRAIN)
    y = np.array([s.label for s in S])
    Ps, Ms, _ = load_all(S)
    print(f"Entrenando v3 con {len(S)} muestras")
    fit_members(Ps, Ms, y, MEMBERS, MODELS_V3)
    probs, _ = predict_test(TEST, TEST / "submission_template.csv", MODELS_V3)
    np.save(OUT_V3 / "test_probs.npy", probs)
    write_submission(TEST, TEST / "submission_template.csv", probs, OUT_V3 / "submission.csv")
    print(f"Tiempo total: {time.time() - t0:.0f}s")
