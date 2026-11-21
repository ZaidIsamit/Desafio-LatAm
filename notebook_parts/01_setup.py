# ============================================================
# 1. Configuración
# ============================================================
# Requisitos: python -m pip install numpy pandas scikit-learn torch matplotlib codecarbon
# Probado en el servidor Cronos (Python 3.10, torch 2.4.1 CPU, numpy 1.26) y en Python 3.14 / torch 2.15.
# Solo CPU: el entrenamiento del modelo final tarda ~2-4 min con 4 hilos.
from pathlib import Path
import glob, json, os, time, warnings
import numpy as np
import torch

warnings.filterwarnings("ignore", category=UserWarning)

# --- Rutas: se detectan solas (./Dataset, ~/Dataset en Cronos, o la variable LSC5_DATA) ---
def _find_dataset():
    for c in [os.environ.get("LSC5_DATA"), "Dataset", Path.home() / "Dataset"]:
        if not c or not Path(c).expanduser().is_dir():
            continue
        root = Path(c).expanduser()
        tr = sorted(p.parent.parent for p in root.glob("**/landmarks/sign_01") if p.is_dir())
        te = sorted(p.parent for p in root.glob("**/submission_template.csv") if (p.parent / "landmarks").is_dir())
        if tr and te:
            return tr[0], te[0]
    raise FileNotFoundError("Dataset no encontrado: descomprime Train.zip/Test.zip o define LSC5_DATA=/ruta")

TRAIN_DIR, TEST_DIR = _find_dataset()   # TRAIN_DIR/landmarks/sign_0X/*.npy · TEST_DIR/landmarks/*.npy + plantilla
OUT = Path("outputs"); MODELS = OUT / "models"; RESULTS = Path("pruebas") / "experimentos" / "results"
OUT.mkdir(exist_ok=True)

# --- Banderas de ejecución (también por variable de entorno: LSC5_RETRAIN=1, LSC5_RUN_LOSO=1) ---
RUN_LOSO = os.environ.get("LSC5_RUN_LOSO") == "1"  # True: recalcula la validación LOSO del modelo final
RETRAIN = os.environ.get("LSC5_RETRAIN") == "1"    # True: reentrena el modelo final y mide su energía

# Hilos: los asignados por Slurm (Cronos: 4); si no, hasta 8
_threads = os.environ.get("SLURM_CPUS_PER_TASK") or os.environ.get("LSC5_THREADS")
torch.set_num_threads(int(_threads) if (_threads or "").isdigit() else min(8, os.cpu_count() or 1))
print("train:", TRAIN_DIR.as_posix(), "\ntest :", TEST_DIR.as_posix())
print("torch", torch.__version__, "· hilos", torch.get_num_threads(), "· RETRAIN", RETRAIN, "· RUN_LOSO", RUN_LOSO)
