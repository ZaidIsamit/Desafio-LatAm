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
# Versión 6 (final): UNA BiGRU de 1 capa SIN features del rostro (100 % deep learning).
# Hallazgo: las features faciales identifican a la persona más que a la seña; al quitarlas la red
# generaliza mejor a firmantes nuevos. Validación exigente (entrena con 1 firmante, valida con 2;
# media de 3 semillas): v5 99,16 % -> v6 99,45 %. LOSO 99,91 %. ~8,6 MFLOPs/muestra, 99.430 parámetros.
# Versiones anteriores en outputs/v1 ... outputs/v5.
NO_FACE = ["pose", "lh_pos", "lh_shape", "rh_pos", "rh_shape", "lh_dist", "rh_dist", "vel"]
MEMBERS = [
    dict(name="gru_noface", kind="nn",
         cfg=dict(arch="gru", h=64, layers=1, mixup=0.4, warp=0.3, strength=1.5, groups=NO_FACE, **GHOST),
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
