"""Entrena el ensamble final con los 3 firmantes públicos y genera submission.csv.

El conjunto de test se usa EXCLUSIVAMENTE para inferencia con modelos ya fijados.
Uso: python train_final.py
"""
import time
from pathlib import Path

import numpy as np
import torch

from lsc5.data import list_train, load_all
from lsc5.ensemble import fit_members, predict_test, write_submission
from lsc5.features import EXTRA_GROUPS, GROUPS

ROOT = Path(__file__).resolve().parent
TRAIN = ROOT / "Dataset/train-001/train"
TEST = ROOT / "Dataset/drive-download-20261104T230416Z-1-002/test/test"
OUT = ROOT / "outputs"
MODELS = OUT / "models"

GHOST = dict(epochs=40, p=0.4, p_mirror_bi=0.5, p_ghost=0.3, d=96)
# Versión 5 (final): BiGRU de 1 capa + ExtraTrees compacto.
# Validación exigente (entrena con 1 firmante, valida con 2; media sobre semillas):
#   v4 (BiGRU 2 capas) 99,00 % · 16,2 MFLOPs   ->   v5 (BiGRU 1 capa) 99,16 % · 10,2 MFLOPs
# LOSO: 99,91 % (1 error en 1.125). Versiones anteriores en outputs/v1 ... outputs/v4.
MEMBERS = [
    dict(name="gru_strong", kind="nn",
         cfg=dict(arch="gru", h=64, layers=1, mixup=0.4, warp=0.3, strength=1.5, **GHOST), seeds=[0], weight=1.0),
    dict(name="extratrees_small", kind="tab", tab="extratrees_small", groups=GROUPS + EXTRA_GROUPS, aug=4,
         seeds=[0], weight=1.0),
]

if __name__ == "__main__":
    torch.set_num_threads(8)
    t0 = time.time()
    S = list_train(TRAIN)
    y = np.array([s.label for s in S])
    Ps, Ms, _ = load_all(S)
    print(f"Entrenando con {len(S)} muestras de {sorted({s.signer for s in S})}")
    # entrenamiento completo (sin reutilizar pesos) midiendo energía con CodeCarbon -> outputs/models/energy.json
    fit_members(Ps, Ms, y, MEMBERS, MODELS, reuse=False, track_energy=True)

    probs, mirrored = predict_test(TEST, TEST / "submission_template.csv", MODELS)
    OUT.mkdir(exist_ok=True)
    np.save(OUT / "test_probs.npy", probs)
    write_submission(TEST, TEST / "submission_template.csv", probs, OUT / "submission.csv")
    print(f"Tiempo total: {time.time() - t0:.0f}s")
