"""Inferencia LSC5: predice la seña de uno o varios archivos de landmarks (.npy).

Usa los pesos ya entrenados (outputs/models/ por defecto) con EXACTAMENTE el preprocesamiento del
entrenamiento (lsc5/data.py). No entrena ni ajusta nada.

Ejemplos:
  python predecir.py Dataset/test/landmarks                           # carpeta -> predicciones.csv
  python predecir.py Dataset/test/landmarks --plantilla Dataset/test/submission_template.csv \
                     --salida submission.csv                          # formato y orden de la competencia
  python predecir.py clip.npy --prob                                  # un archivo, con probabilidades
  python predecir.py Dataset/test/landmarks --modelos outputs/cronos/models

Salida: CSV video_id,predicted_sign. Con --prob, otro CSV con la probabilidad de cada seña, la
confianza y si la muestra se reflejó (mano dominante izquierda). En la validación exigente, solo 1
de 6.300 predicciones con confianza >= 0,6 fue incorrecta; las de confianza < 0,6 se marcan "dudosas".
"""
import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np
import torch

from lsc5.data import CLASS_NAMES, CLASSES, canon_of, preprocess
from lsc5.ensemble import predict_members, validate_submission

ROOT = Path(__file__).resolve().parent
UMBRAL_DUDA = 0.6


def cargar(ruta: Path) -> np.ndarray:
    x = np.load(ruta, allow_pickle=False)
    if x.ndim != 2 or x.shape[1] != 1662:
        raise ValueError(f"{ruta.name}: forma {x.shape}; se esperaba (n_fotogramas, 1662) de MediaPipe Holistic")
    if len(x) < 2 or not np.isfinite(x).all():
        raise ValueError(f"{ruta.name}: menos de 2 fotogramas o valores no finitos")
    return x


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("entrada", help="archivo .npy o carpeta con .npy")
    ap.add_argument("--modelos", default=str(ROOT / "outputs" / "models"), help="carpeta con members.json y pesos")
    ap.add_argument("--plantilla", help="submission_template.csv: ordena y valida la salida como pide la competencia")
    ap.add_argument("--salida", default="predicciones.csv")
    ap.add_argument("--prob", action="store_true", help="guarda también probabilidades y confianza")
    a = ap.parse_args()
    torch.set_num_threads(1)

    ent, modelos = Path(a.entrada), Path(a.modelos)
    if not (modelos / "members.json").exists():
        sys.exit(f"No hay modelo en {modelos} (falta members.json)")
    if a.plantilla:
        with open(a.plantilla, newline="", encoding="utf-8") as fh:
            ids = [r["video_id"] for r in csv.DictReader(fh)]
        rutas = [ent / f"{i}.npy" for i in ids]
        faltan = [r.name for r in rutas if not r.exists()]
        if faltan:
            sys.exit(f"Faltan {len(faltan)} archivos de la plantilla en {ent}, p. ej. {faltan[:3]}")
    else:
        rutas = sorted(ent.glob("*.npy")) if ent.is_dir() else [ent]
    if not rutas:
        sys.exit(f"No se encontraron archivos .npy en {ent}")

    import json
    metodo = canon_of(json.loads((modelos / "members.json").read_text()))
    t0 = time.perf_counter()
    Ps, Ms, mir = [], [], []
    for r in rutas:
        P, M, m = preprocess(cargar(r), metodo=metodo)
        Ps.append(P); Ms.append(M); mir.append(m)
    probs = predict_members(Ps, Ms, modelos)
    ms = 1000 * (time.perf_counter() - t0) / len(rutas)
    pred, conf = probs.argmax(1), probs.max(1)

    salida = Path(a.salida)
    salida.parent.mkdir(parents=True, exist_ok=True)
    with open(salida, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["video_id", "predicted_sign"])
        w.writerows([r.stem, CLASSES[p]] for r, p in zip(rutas, pred))
    if a.plantilla:
        validate_submission(salida, a.plantilla)
    print(f"{len(rutas)} predicciones -> {salida} ({ms:.1f} ms por muestra, 1 hilo)")

    if a.prob:
        rp = salida.with_name(salida.stem + "_prob.csv")
        with open(rp, "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["video_id", "predicted_sign", "seña", "confianza", "dudosa", "reflejada"] + CLASSES)
            for r, p, c, m, pr in zip(rutas, pred, conf, mir, probs):
                w.writerow([r.stem, CLASSES[p], CLASS_NAMES[p], f"{c:.4f}", int(c < UMBRAL_DUDA), int(m)]
                           + [f"{v:.4f}" for v in pr])
        print(f"Probabilidades -> {rp}")

    if len(rutas) == 1:
        orden = np.argsort(-probs[0])
        print(f"\n{rutas[0].name}: {CLASS_NAMES[pred[0]]} ({CLASSES[pred[0]]}) · confianza {conf[0]:.2f}"
              + (" · DUDOSA" if conf[0] < UMBRAL_DUDA else ""))
        for i in orden:
            print(f"  {CLASS_NAMES[i]:14s} {probs[0, i]:.3f}")
    else:  # sin conteos por clase: en el test no se inspecciona la distribución de predicciones
        print(f"Dudosas (confianza < {UMBRAL_DUDA}): {int((conf < UMBRAL_DUDA).sum())} · reflejadas: {int(np.sum(mir))}")


if __name__ == "__main__":
    main()
