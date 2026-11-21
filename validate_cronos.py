"""Validación del modelo final (v7) en el formato del manual de Cronos (capítulos 9 y 10).

Dos esquemas, ambos SIN fuga de datos (solo datos de entrenamiento):
  sesion  En cada clase se reservan 2 de las 9 sesiones (firmante_vista_cámara) para validar, como
          los scripts de ejemplo del servidor. Es directamente comparable con sus referencias
          (regresión logística ≈ 82 %, red de ejemplo ≈ 54 %).
  loso    Leave-One-Signer-Out: entrena con 2 personas y valida con la tercera (más exigente:
          simula a la persona nueva del test).

Por cada esquema escribe en <out>/<esquema>/:
  metricas.json, reporte_clasificacion.txt/.csv, matriz_confusion.png, predicciones_validacion.csv

Uso: python validate_cronos.py [--esquemas sesion loso] [--semillas 0 1 2]
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix, f1_score,
                             precision_score, recall_score)

from lsc5.data import CLASS_NAMES, CLASSES, canon_of, cpu_threads, find_dataset, list_train, load_all
from lsc5.train import DEFAULT, predict_proba, train_model, train_teachers
from train_final import FINAL, miembros

ROOT = Path(__file__).resolve().parent


def session_of(s) -> str:
    return f"{s.signer}_{s.view}_{s.camera}"


def session_split(S, n_val: int = 2, seed: int = 42):
    """Índices (train, val): por clase, n_val sesiones completas quedan para validación."""
    rng = np.random.default_rng(seed)
    y = np.array([s.label for s in S]); ses = np.array([session_of(s) for s in S])
    val = np.zeros(len(S), bool)
    held = {}
    for c in range(len(CLASSES)):
        opts = sorted(set(ses[y == c]))
        pick = sorted(rng.choice(opts, size=min(n_val, len(opts) - 1), replace=False).tolist())
        held[CLASSES[c]] = pick
        val |= (y == c) & np.isin(ses, pick)
    return np.flatnonzero(~val), np.flatnonzero(val), held


def fit_predict(Ps, Ms, y, tr, va, cfg, seeds):
    pr = 0
    Pt, Mt = [Ps[i] for i in tr], [Ms[i] for i in tr]
    teachers = train_teachers(Pt, Mt, y[tr], cfg)  # None salvo en variantes destiladas
    for sd in seeds:
        m = train_model(Pt, Mt, y[tr], cfg, seed=sd, teachers=teachers)
        pr = pr + predict_proba(m, [Ps[i] for i in va], [Ms[i] for i in va], cfg["T"])
    n_params = sum(p.numel() for p in m.parameters())
    return pr / len(seeds), n_params


def save_report(out: Path, S, idx, y_true, probs, extra: dict):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    out.mkdir(parents=True, exist_ok=True)
    pred = probs.argmax(1)
    m = dict(accuracy=accuracy_score(y_true, pred), f1_macro=f1_score(y_true, pred, average="macro"),
             precision_macro=precision_score(y_true, pred, average="macro", zero_division=0),
             recall_macro=recall_score(y_true, pred, average="macro", zero_division=0),
             n_val=int(len(idx)), errores=int((pred != y_true).sum()), **extra)
    (out / "metricas.json").write_text(json.dumps(m, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
    names = [f"{c} ({n})" for c, n in zip(CLASSES, CLASS_NAMES)]
    (out / "reporte_clasificacion.txt").write_text(
        classification_report(y_true, pred, target_names=names, digits=4, zero_division=0), encoding="utf-8")
    rep = classification_report(y_true, pred, target_names=CLASSES, output_dict=True, zero_division=0)
    with open(out / "reporte_clasificacion.csv", "w", encoding="utf-8") as fh:
        fh.write("clase,precision,recall,f1,soporte\n")
        for c in CLASSES + ["macro avg", "weighted avg"]:
            r = rep[c]
            fh.write(f"{c},{r['precision']:.4f},{r['recall']:.4f},{r['f1-score']:.4f},{int(r['support'])}\n")
    with open(out / "predicciones_validacion.csv", "w", encoding="utf-8") as fh:
        fh.write("clip,sesion,clase_real,clase_predicha,confianza\n")
        for i, t, p, pr in zip(idx, y_true, pred, probs):
            fh.write(f"{S[i].video_id},{session_of(S[i])},{CLASSES[t]},{CLASSES[p]},{pr.max():.4f}\n")
    cm = confusion_matrix(y_true, pred, labels=range(len(CLASSES)))
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.imshow(cm, cmap="Blues")
    for i in range(len(CLASSES)):
        for j in range(len(CLASSES)):
            ax.text(j, i, cm[i, j], ha="center", va="center", color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xticks(range(5), CLASS_NAMES, rotation=30, ha="right"); ax.set_yticks(range(5), CLASS_NAMES)
    ax.set_xlabel("Predicha"); ax.set_ylabel("Real")
    ax.set_title(f"{extra['esquema']}: accuracy {m['accuracy']:.4f} · F1 macro {m['f1_macro']:.4f}")
    fig.tight_layout(); fig.savefig(out / "matriz_confusion.png", dpi=150); plt.close(fig)
    print(f"  {extra['esquema']}: accuracy {m['accuracy']:.4f} · F1 macro {m['f1_macro']:.4f} · "
          f"errores {m['errores']}/{m['n_val']}", flush=True)
    return m


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data")
    ap.add_argument("--variante", default=FINAL, help="variante de train_final.py (v7 oficial, v6, v6_ens2, ...)")
    ap.add_argument("--out", help="por defecto outputs/cronos/validacion (o validacion_<variante>)")
    ap.add_argument("--esquemas", nargs="+", default=["sesion", "loso"], choices=["sesion", "loso"])
    ap.add_argument("--semillas", nargs="+", type=int, help="semillas promediadas (por defecto, las de la variante)")
    ap.add_argument("--semilla-division", type=int, default=42, help="semilla de la división por sesión (manual: 42)")
    ap.add_argument("--val-grupos", type=int, default=2, help="sesiones por clase reservadas (manual: 2)")
    args = ap.parse_args()
    mem = miembros(args.variante)[0]
    args.semillas = args.semillas or mem["seeds"]
    args.out = args.out or str(ROOT / "outputs" / "cronos" /
                               ("validacion" if args.variante == FINAL else f"validacion_{args.variante}"))

    torch.set_num_threads(cpu_threads())
    train_dir, _ = find_dataset(args.data)
    S = list_train(train_dir)
    y = np.array([s.label for s in S]); sg = np.array([s.signer for s in S])
    cfg = {**DEFAULT, **mem["cfg"]}
    Ps, Ms, _ = load_all(S, metodo=canon_of(cfg))
    base = dict(modelo=f"{args.variante}: BiGRU 1 capa sin rostro (d={cfg['d']}, h={cfg['h']})", semillas=args.semillas, cpus=torch.get_num_threads(),
                torch=torch.__version__, configuracion=cfg)
    print(f"{len(S)} clips · {len(set(map(session_of, S)))} sesiones · hilos {torch.get_num_threads()}", flush=True)
    resumen = {}

    if "sesion" in args.esquemas:
        t0 = time.time()
        tr, va, held = session_split(S, args.val_grupos, args.semilla_division)
        pr, npar = fit_predict(Ps, Ms, y, tr, va, cfg, args.semillas)
        resumen["sesion"] = save_report(Path(args.out) / "sesion", S, va, y[va], pr, dict(
            esquema="sesion", n_train=int(len(tr)), sesiones_validacion=held, parametros=npar,
            segundos=time.time() - t0, **base))

    if "loso" in args.esquemas:
        t0 = time.time()
        oof = np.zeros((len(y), 5), np.float32); por_firmante = {}
        for s in sorted(set(sg)):
            tr, va = np.flatnonzero(sg != s), np.flatnonzero(sg == s)
            oof[va], npar = fit_predict(Ps, Ms, y, tr, va, cfg, args.semillas)
            por_firmante[s] = float((oof[va].argmax(1) == y[va]).mean())
            print(f"    valida {s}: accuracy {por_firmante[s]:.4f}", flush=True)
        idx = np.arange(len(y))
        resumen["loso"] = save_report(Path(args.out) / "loso", S, idx, y, oof, dict(
            esquema="loso", accuracy_por_firmante=por_firmante, parametros=npar,
            segundos=time.time() - t0, **base))

    Path(args.out).mkdir(parents=True, exist_ok=True)
    (Path(args.out) / "resumen.json").write_text(json.dumps(
        {k: {m: v[m] for m in ("accuracy", "f1_macro", "errores", "n_val", "segundos")} for k, v in resumen.items()},
        indent=1), encoding="utf-8")
