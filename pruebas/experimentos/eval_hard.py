"""Evalúa modelos y ensambles con la validación exigente (entrena con 1 firmante, valida con 2).

Uso: python pruebas/experimentos/eval_hard.py "gru_ghost" "gru_ghost+gru_ghost_mix" "gru_ghost+gru_ghost_mix+et" ...
     (sin argumentos evalúa cada configuración disponible por separado)
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from lsc5.data import find_dataset, list_train  # noqa: E402

HARD = ROOT / "pruebas" / "experimentos" / "hard"
SIGNERS = ["M02", "M03", "M04"]


def load(name, tta):
    fs = sorted(HARD.glob(f"{name}_s*.npz"))
    if not fs:
        raise FileNotFoundError(name)
    return np.mean([np.load(f)["tta" if tta else "notta"] for f in fs], 0), len(fs)


def evaluate(expr, y, sg, tta):
    parts = expr.split("+")
    loaded = [load(p, tta) for p in parts]
    pr = np.mean([l[0] for l in loaded], 0)
    accs, nll, low = [], [], 0
    for k, s in enumerate(SIGNERS):
        va = sg != s
        p = pr[k, va]
        accs.append((p.argmax(1) == y[va]).mean())
        nll.append(-np.log(np.clip(p[np.arange(va.sum()), y[va]], 1e-6, 1)).mean())
        srt = np.sort(p, 1)
        low += int((srt[:, -1] - srt[:, -2] < 0.3).sum())
    seeds = "/".join(str(l[1]) for l in loaded)
    return accs, float(np.mean(accs)), float(np.mean(nll)), low, seeds


if __name__ == "__main__":
    S = list_train(find_dataset()[0])
    y = np.array([s.label for s in S]); sg = np.array([s.signer for s in S])
    exprs = sys.argv[1:] or sorted({f.stem.rsplit("_s", 1)[0] for f in HARD.glob("*.npz")})
    print(f"{'modelo':38s} {'TTA':3s}  train=M02  train=M03  train=M04 | media   logloss  dudosos  semillas")
    for e in exprs:
        for tta in (False, True):
            try:
                accs, m, nll, low, seeds = evaluate(e, y, sg, tta)
            except FileNotFoundError as err:
                print(f"{e:38s} falta {err}"); break
            print(f"{e:38s} {'sí' if tta else 'no':3s}  " + "  ".join(f"{a:9.4f}" for a in accs)
                  + f" | {m:.4f}  {nll:.4f}  {low:7d}  {seeds}")
