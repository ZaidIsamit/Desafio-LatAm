"""Entrena el modelo final (v7) con los 3 firmantes públicos y genera submission.csv.

El conjunto de test se usa EXCLUSIVAMENTE para inferencia con el modelo ya fijado.

Uso local:    python train_final.py
Uso Cronos:   sbatch cronos/job_final.sbatch      (ver documentos/CRONOS.md)

Salidas (por defecto en outputs/cronos/):
  models/            pesos, members.json, energy.json + emissions.csv (CodeCarbon), efficiency.json
  submission.csv     predicciones del test (validadas contra la plantilla)
  run_info.json      hardware, versiones, tiempos y concordancia con la submission de referencia
"""
import argparse
import json
import shutil
import time
from pathlib import Path

import numpy as np
import torch

from lsc5.data import canon_of, cpu_threads, find_dataset, list_train, load_all
from lsc5.efficiency import efficiency_report
from lsc5.ensemble import fit_members, predict_test, write_submission

ROOT = Path(__file__).resolve().parent

GHOST = dict(epochs=40, p=0.4, p_mirror_bi=0.5, p_ghost=0.3, d=96)
# Versión 6 (final): UNA BiGRU de 1 capa SIN features del rostro (100 % deep learning).
# Hallazgo: las features faciales identifican a la persona más que a la seña; al quitarlas la red
# generaliza mejor a firmantes nuevos. Validación exigente (entrena con 1 firmante, valida con 2;
# media de 3 semillas): v5 99,16 % -> v6 99,45 %. LOSO 99,91 %. ~8,6 MFLOPs/muestra, 99.430 parámetros.
# Versión 7 (final): la red de v6 sin cambios, con la mano dominante decidida por el recorrido del
# centroide de la mano en vez del de la muñeca. Exigente 99,66 % (v6: 99,73 %, misma diferencia que
# el ruido entre semillas), LOSO 100 %, por sesión 100 %, y robustez global ante 19 perturbaciones
# anatómicas y de detección 99,26 % (v6: 98,80 %); con ruido 99,96 % (v6: 98,40 %). Mismo costo.
# Versiones anteriores en outputs/v1 ... outputs/v6.
NO_FACE = ["pose", "lh_pos", "lh_shape", "rh_pos", "rh_shape", "lh_dist", "rh_dist", "vel"]
V6_CFG = dict(arch="gru", h=64, layers=1, mixup=0.4, warp=0.3, strength=1.5, groups=NO_FACE, **GHOST)

# Variantes evaluadas en Cronos (pruebas/experimentos/barrido_cronos.py). Mismo preprocesamiento, features y
# entrenamiento que v6; solo cambia el ancho de la red y cuántas semillas se promedian.
#   <tamaño>        una red (semilla 0)         p. ej. v6, c48, c32
#   <tamaño>_ens<N> promedio de N semillas      p. ej. v6_ens3, c32_ens2
#   kd*: destilación; la alumna imita el promedio de 3 profesoras (solo cambia el entrenamiento: el
#        costo de inferencia es el de UNA red). c32kd: alumna angosta con profesoras del tamaño de v6.
#   ang: v6 + ángulos de los dedos y orientación de la palma (la configuración es el parámetro clave).
KD = dict(kd=3, kd_alpha=0.5, kd_T=2.0)
TAMANOS = {"v6": {}, "c48": dict(d=64, h=48), "c32": dict(d=64, h=32),
           "ang": dict(groups=NO_FACE + ["lh_angles", "rh_angles"]),
           "kd": KD, "c32kd": dict(d=64, h=32, **KD, kd_teacher=dict(d=96, h=64)),
           # robustez al temblor de los landmarks: más ruido al entrenar (v6 usa 0,008 anchos de hombro)
           # y/o suavizado temporal [1,2,1] dentro del modelo
           "ruido2": dict(noise=0.02), "ruido3": dict(noise=0.03),
           "suave": dict(smooth=1), "suave_ruido2": dict(smooth=1, noise=0.02),
           # v7: v6 con la mano dominante decidida por el recorrido del CENTROIDE de la mano (no de la
           # muñeca); robusta al temblor de los landmarks (ver lsc5/data.py: dominant_is_left)
           "v7": dict(canon="centroide"),
           # + suavizado temporal (anatomía) y/o pérdidas de mano más largas al entrenar (ráfagas)
           "v7s": dict(canon="centroide", smooth=1),
           "v7d": dict(canon="centroide", p_drop=0.3, drop_frac=0.5),
           "v7sd": dict(canon="centroide", smooth=1, p_drop=0.3, drop_frac=0.5)}


FINAL = "v7"  # modelo oficial


def miembros(variante: str = FINAL) -> list[dict]:
    base, _, ens = variante.partition("_ens")
    if base not in TAMANOS or (ens and not ens.isdigit()):
        raise ValueError(f"variante desconocida: {variante} (tamaños {list(TAMANOS)}, sufijo opcional _ens2/_ens3)")
    name = "gru_noface" if base == "v6" else f"gru_noface_{base}"
    return [dict(name=name, kind="nn", cfg={**V6_CFG, **TAMANOS[base]},
                 seeds=list(range(int(ens) if ens else 1)), weight=1.0)]


MEMBERS = miembros(FINAL)


def agreement(a: Path, b: Path) -> dict | None:
    """Concordancia entre dos submissions (mismos video_id)."""
    if not (a.exists() and b.exists()) or a.resolve() == b.resolve():
        return None
    import csv
    ra = {r["video_id"]: r["predicted_sign"] for r in csv.DictReader(open(a, encoding="utf-8"))}
    rb = {r["video_id"]: r["predicted_sign"] for r in csv.DictReader(open(b, encoding="utf-8"))}
    if set(ra) != set(rb):
        return None
    diff = sorted(k for k in ra if ra[k] != rb.get(k))
    return dict(referencia=str(b), iguales=len(ra) - len(diff), total=len(ra), distintos=diff)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", help="carpeta del dataset (por defecto: ./Dataset o ~/Dataset)")
    ap.add_argument("--variante", default=FINAL, help="v7 (oficial, por defecto), v6, v6_ens2, c32, ... (ver TAMANOS)")
    ap.add_argument("--out", help="carpeta de salida (por defecto outputs/cronos, o outputs/cronos_<variante>)")
    ap.add_argument("--ref", default=str(ROOT / "entregables" / "submission.csv"),
                    help="submission de referencia para medir concordancia")
    ap.add_argument("--no-eff", action="store_true", help="no medir GFLOPs/latencia")
    args = ap.parse_args()

    members = miembros(args.variante)
    torch.set_num_threads(cpu_threads())
    train_dir, test_dir = find_dataset(args.data)
    out = Path(args.out or ROOT / "outputs" / ("cronos" if args.variante == FINAL else f"cronos_{args.variante}"))
    models = out / "models"
    out.mkdir(parents=True, exist_ok=True)
    print(f"variante: {args.variante} · {members[0]['name']} · semillas {members[0]['seeds']}")
    print(f"train: {train_dir}\ntest : {test_dir}\nsalida: {out}\nhilos: {torch.get_num_threads()} · torch {torch.__version__}")

    t0 = time.time()
    S = list_train(train_dir)
    y = np.array([s.label for s in S])
    metodo = canon_of(members)
    Ps, Ms, _ = load_all(S, metodo=metodo)
    print(f"Canonicalización de la mano dominante: {metodo}")
    print(f"Entrenando con {len(S)} muestras de {sorted({s.signer for s in S})}", flush=True)
    # entrenamiento completo (sin reutilizar pesos) midiendo energía con CodeCarbon -> models/energy.json
    energy = fit_members(Ps, Ms, y, members, models, reuse=False, track_energy=True)

    template = test_dir / "submission_template.csv"
    probs, mirrored = predict_test(test_dir, template, models)
    np.save(out / "test_probs.npy", probs)
    write_submission(test_dir, template, probs, out / "submission.csv")
    # sin conteos por clase: la distribución de predicciones del test no se inspecciona (reporte §9)
    total_s = time.time() - t0

    eff = None
    if not args.no_eff:
        eff = efficiency_report(models, S[::11][:100])  # medido con muestras de ENTRENAMIENTO
        (models / "efficiency.json").write_text(json.dumps(eff, indent=1, default=float))
        print(f"GFLOPs/muestra {eff['gflops_per_sample']:.4f} · parámetros {eff['total_params']:,} · "
              f"latencia {eff['latency_ms_batch1_cpu_1thread']:.1f} ms (1 hilo)")

    agr = agreement(out / "submission.csv", Path(args.ref))
    if agr:
        print(f"Concordancia con {agr['referencia']}: {agr['iguales']}/{agr['total']} iguales")
    info = dict(variante=args.variante, miembros=members, energia=energy, eficiencia=eff and {k: v for k, v in eff.items() if k != "members"},
                tiempo_total_s=total_s, test_reflejadas=int(mirrored.sum()), concordancia=agr)
    (out / "run_info.json").write_text(json.dumps(info, indent=1, default=str, ensure_ascii=False), encoding="utf-8")
    shutil.copy(Path(__file__), out / "train_final.py")  # deja constancia del script exacto usado
    print(f"Tiempo total (entrenamiento + test): {total_s:.0f}s -> {(out / 'submission.csv').resolve()}")
