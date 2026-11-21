"""Ejecuta el análisis fonológico y de robustez del modelo final (LOSO, sólo entrenamiento)."""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from lsc5.analysis import fit_fold_models, phonological_importance, robustness  # noqa: E402
from lsc5.data import canon_of, cpu_threads, find_dataset, list_train, load_all  # noqa: E402
from train_final import MEMBERS  # noqa: E402

torch.set_num_threads(cpu_threads())
OUT = ROOT / "pruebas" / "experimentos" / "analysis"
if __name__ == "__main__":
    S = list_train(find_dataset()[0])
    y = np.array([s.label for s in S]); sg = np.array([s.signer for s in S])
    metodo = canon_of(MEMBERS)
    Ps, Ms, _ = load_all(S, metodo=metodo)
    t0 = time.time()
    fit_fold_models(Ps, Ms, y, sg, MEMBERS, OUT / "folds")
    print(f"modelos por fold listos ({time.time()-t0:.0f}s)", flush=True)
    imp = phonological_importance(Ps, Ms, y, sg, OUT / "folds")
    (OUT / "phonological_importance.json").write_text(json.dumps(imp, indent=1, ensure_ascii=False), encoding="utf-8")
    print("importancia lista", flush=True)
    for k, v in imp.items():
        print(f"  {k:36s}", {c: round(x, 1) for c, x in v.items()}, flush=True)
    rob = robustness(S, y, sg, OUT / "folds", metodo=metodo)
    (OUT / "robustness.json").write_text(json.dumps(rob, indent=1))
    for k, v in rob.items():
        print(f"  {k:15s}", v, flush=True)
    print(f"TOTAL {time.time()-t0:.0f}s")
