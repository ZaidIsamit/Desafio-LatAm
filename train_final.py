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

ROOT = Path(__file__).resolve().parent
TRAIN = ROOT / "Dataset/train-001/train"
TEST = ROOT / "Dataset/drive-download-20261104T230416Z-1-002/test/test"
OUT = ROOT / "outputs"
MODELS = OUT / "models"

GHOST = dict(epochs=40, p=0.4, p_mirror_bi=0.5, p_ghost=0.3, d=96)
MEMBERS = [
    dict(name="gru_ghost", kind="nn", cfg=dict(arch="gru", h=64, **GHOST), seeds=[0, 1, 2], weight=1.0),
    dict(name="gru_ghost_mixup", kind="nn", cfg=dict(arch="gru", h=64, mixup=0.4, **GHOST), seeds=[0, 1, 2], weight=1.0),
]
# El ConvTransformer con mano fantasma (LOSO 98,5 % con 3 semillas, inestable en M02) se evaluó
# como tercer miembro y se descartó: añadía errores y casos de baja confianza al ensamble.

if __name__ == "__main__":
    torch.set_num_threads(8)
    t0 = time.time()
    S = list_train(TRAIN)
    y = np.array([s.label for s in S])
    Ps, Ms, _ = load_all(S)
    print(f"Entrenando con {len(S)} muestras de {sorted({s.signer for s in S})}")
    fit_members(Ps, Ms, y, MEMBERS, MODELS)

    probs, mirrored = predict_test(TEST, TEST / "submission_template.csv", MODELS)
    OUT.mkdir(exist_ok=True)
    np.save(OUT / "test_probs.npy", probs)
    write_submission(TEST, TEST / "submission_template.csv", probs, OUT / "submission.csv")
    print(f"Tiempo total: {time.time() - t0:.0f}s")
