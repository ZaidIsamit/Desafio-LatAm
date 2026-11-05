# ============================================================
# 1. Configuración
# ============================================================
# Requisitos: python -m pip install numpy pandas scikit-learn torch matplotlib
# (CPU es suficiente: el entrenamiento completo del ensamble tarda ~15-20 min en 8 hilos)
from pathlib import Path
import glob, json, os, time, warnings
import numpy as np
import torch

warnings.filterwarnings("ignore", category=UserWarning)

# --- Rutas: ajustar si la estructura es distinta -------------------------------
DATA = Path("Dataset")
TRAIN_DIR = DATA / "train-001" / "train"                 # contiene landmarks/sign_0X/*.npy
TEST_DIR = DATA / "drive-download-20261104T230416Z-1-002" / "test" / "test"  # landmarks/*.npy + submission_template.csv
if not TEST_DIR.exists():  # búsqueda automática de la plantilla del test
    hits = glob.glob(str(DATA / "**" / "submission_template.csv"), recursive=True)
    TEST_DIR = Path(hits[0]).parent
OUT = Path("outputs"); MODELS = OUT / "models"; RESULTS = Path("experiments") / "results"
OUT.mkdir(exist_ok=True)

# --- Banderas de ejecución -----------------------------------------------------
RUN_LOSO = False   # True: recalcula la validación LOSO del modelo final (~30 min CPU)
RETRAIN = False    # True: reentrena el ensamble final; False: usa los pesos de outputs/models si existen

torch.set_num_threads(min(8, os.cpu_count() or 1))
print("train:", TRAIN_DIR.resolve(), "\ntest :", TEST_DIR.resolve())
print("torch", torch.__version__)
