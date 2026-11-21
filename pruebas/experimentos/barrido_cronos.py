"""Barrido final en Cronos: ¿una red más angosta o un ensamble de semillas mejora a v6?

Motivación (medida con las probabilidades ya guardadas en pruebas/experimentos/hard/):
  * v6 con UNA semilla varía según la semilla en la validación exigente: 99,82 / 98,98 / 99,56 %
    (media 99,45 %). Promediar las 3 semillas da 99,73 % y quita la peor caída (Con gusto -> Qué
    necesitas), pero triplica GFLOPs y parámetros (criterios de desempate).
  * Sin el rostro, las redes más angostas no se habían probado. Si una red de d=64/h=32 rinde igual,
    un ensamble de 2 cuesta MENOS que v6.

Protocolo: validación exigente (entrena con 1 firmante, valida con los otros 2), igual que
pruebas/experimentos/run_hard.py. Solo datos de entrenamiento; el test no se toca.

Regla de decisión, fijada ANTES de ver los resultados:
  1. Para variantes de 1 semilla se usa la accuracy MEDIA sobre semillas (lo esperable con una semilla
     cualquiera), no la mejor; para ensambles de N, la media sobre las combinaciones de N semillas.
  2. Gana la mayor accuracy media. Entre las que quedan a <= 0,10 puntos de la mejor (~2 errores de
     2.250, ruido), gana la de menos GFLOPs y luego la de menos parámetros.
  3. La elegida se confirma con LOSO (validate_cronos.py --variante X) antes de entregarla.

Uso:
  python pruebas/experimentos/barrido_cronos.py --entrenar c48 c32     # entrena lo que falte y evalúa
  python pruebas/experimentos/barrido_cronos.py                        # solo evalúa lo ya entrenado (segundos)
Salida: pruebas/experimentos/barrido/tabla.md y tabla.json
"""
import argparse
import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from lsc5.efficiency import feature_flops, gru_flops, nn_params, preprocess_flops  # noqa: E402
from lsc5.train import DEFAULT, build, predict_proba, train_model, train_teachers  # noqa: E402
from train_final import TAMANOS, miembros  # noqa: E402

HARD = ROOT / "pruebas" / "experimentos" / "hard"
OUT = ROOT / "pruebas" / "experimentos" / "barrido"
SIGNERS = ["M02", "M03", "M04"]
N_FRAMES = 56            # fotogramas medios del train (para el costo del preprocesamiento)
TOL = 0.0010             # 0,10 puntos


def npz_name(base: str) -> str:
    return f"noface_{base}"


def cargar(base: str) -> dict[int, np.ndarray]:
    """Probabilidades (3, N, 5) por semilla. v6 usa las del desarrollo si no se reentrenó en Cronos."""
    names = [npz_name(base)] + (["gru_l1_noface"] if base == "v6" else [])
    for n in names:
        fs = sorted(HARD.glob(f"{n}_s*.npz"))
        if fs:
            return {int(f.stem.rsplit("_s", 1)[1]): np.load(f)["notta"] for f in fs}, n
    return {}, None


def costo(base: str) -> tuple[int, int]:
    cfg = {**DEFAULT, **miembros(base)[0]["cfg"]}
    m = build(cfg)
    return gru_flops(m, cfg["T"]) + feature_flops(cfg["T"], m.norm.mean.numel()), nn_params(m)


def etiquetas(n: int):
    """y y firmante en el orden de list_train (por clase; dentro de cada clase M02, M03, M04)."""
    from lsc5.data import find_dataset, list_train
    try:
        S = list_train(find_dataset()[0])
        if len(S) == n:
            return np.array([s.label for s in S]), np.array([s.signer for s in S])
    except FileNotFoundError:
        pass
    assert n == 1125, f"sin dataset no se pueden reconstruir {n} etiquetas"
    return np.repeat(np.arange(5), 225), np.tile(np.repeat(SIGNERS, 75), 5)


def acc_hard(pr, y, sg):
    return [float((pr[k, sg != s].argmax(1) == y[sg != s]).mean()) for k, s in enumerate(SIGNERS)]


def entrenar(bases, semillas):
    from lsc5.data import canon_of, cpu_threads, find_dataset, list_train, load_all
    torch.set_num_threads(cpu_threads())
    S = list_train(find_dataset()[0])
    y = np.array([s.label for s in S]); sg = np.array([s.signer for s in S])
    cache = {}
    HARD.mkdir(parents=True, exist_ok=True)
    print(f"{len(S)} clips · hilos {torch.get_num_threads()} · torch {torch.__version__}", flush=True)
    for base in bases:
        cfg = {**DEFAULT, **miembros(base)[0]["cfg"]}
        metodo = canon_of(cfg)
        if metodo not in cache:
            cache[metodo] = load_all(S, metodo=metodo)[:2]
        Ps, Ms = cache[metodo]
        pend = [sd for sd in semillas if not (HARD / f"{npz_name(base)}_s{sd}.npz").exists()]
        if not pend:
            print(base, "ya entrenado"); continue
        t0 = time.time()
        pr = {sd: np.full((3, len(y), 5), np.nan, np.float32) for sd in pend}
        pr_tta = {sd: v.copy() for sd, v in pr.items()}
        for k, s in enumerate(SIGNERS):
            tr, va = np.flatnonzero(sg == s), np.flatnonzero(sg != s)
            Pt, Mt = [Ps[i] for i in tr], [Ms[i] for i in tr]
            Pv, Mv = [Ps[i] for i in va], [Ms[i] for i in va]
            teachers = train_teachers(Pt, Mt, y[tr], cfg)  # destilación: una vez por partición
            for sd in pend:
                m = train_model(Pt, Mt, y[tr], cfg, seed=sd, teachers=teachers)
                pr[sd][k, va] = predict_proba(m, Pv, Mv, cfg["T"])
                pr_tta[sd][k, va] = predict_proba(m, Pv, Mv, cfg["T"], tta=True)
            print(f"  {base}: partición entrena={s} lista ({time.time()-t0:.0f}s)", flush=True)
        for sd in pend:
            np.savez(HARD / f"{npz_name(base)}_s{sd}.npz", notta=pr[sd], tta=pr_tta[sd])
            print(f"{base} s{sd}: exigente {np.mean(acc_hard(pr[sd], y, sg)):.4f}", flush=True)


def evaluar():
    filas = []
    for base in TAMANOS:
        prs, fuente = cargar(base)
        if not prs:
            print(f"{base}: sin resultados todavía"); continue
        y, sg = etiquetas(next(iter(prs.values())).shape[1])
        fl, par = costo(base)
        for n in range(1, len(prs) + 1):
            combos = list(itertools.combinations(sorted(prs), n))
            res = [acc_hard(np.mean([prs[s] for s in c], 0), y, sg) for c in combos]
            medias = [float(np.mean(r)) for r in res]
            filas.append(dict(
                variante=base if n == 1 else f"{base}_ens{n}", fuente=fuente, semillas_disponibles=sorted(prs),
                combinaciones=len(combos), acc_media=float(np.mean(medias)), acc_peor=float(np.min(medias)),
                acc_mejor=float(np.max(medias)), peor_firmante=float(np.min(res)),
                errores_medios=float(np.mean([(1 - m) * 2250 for m in medias])),
                gflops=(n * fl + preprocess_flops(N_FRAMES)) / 1e9, parametros=n * par))
    if not filas:
        return None
    best = max(f["acc_media"] for f in filas)
    cand = [f for f in filas if f["acc_media"] >= best - TOL - 1e-12]
    elegida = min(cand, key=lambda f: (f["gflops"], f["parametros"]))
    for f in filas:
        f["recomendada"] = f is elegida
    filas.sort(key=lambda f: -f["acc_media"])

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "tabla.json").write_text(json.dumps(dict(regla=__doc__.split("Regla de decisión")[1].split("Uso:")[0].strip(),
                                                    filas=filas, recomendada=elegida["variante"]), indent=1,
                                               ensure_ascii=False), encoding="utf-8")
    lines = ["| Variante | Exigente (media) | Peor / mejor combinación | Peor partición | GFLOPs | Parámetros | |",
             "|---|---|---|---|---|---|---|"]
    for f in filas:
        lines.append(f"| {f['variante']} | {100*f['acc_media']:.2f} % | {100*f['acc_peor']:.2f} / {100*f['acc_mejor']:.2f} % "
                     f"| {100*f['peor_firmante']:.2f} % | {f['gflops']:.4f} | {f['parametros']:,} "
                     f"| {'mejor por exigente' if f['recomendada'] else ''} |")
    md = "\n".join(lines)
    (OUT / "tabla.md").write_text(md + "\n", encoding="utf-8")
    print(md)
    print(f"\nMejor por la regla de exactitud exigente: {elegida['variante']}. La decisión final considera también la robustez "
          "(pruebas/experimentos/robustez_variantes.py; reporte, sección 8). Para confirmar y entrenar una variante:")
    print(f"  sbatch cronos/job_validar.sbatch --variante {elegida['variante']} --esquemas loso sesion")
    print(f"  sbatch cronos/job_final.sbatch --variante {elegida['variante']}")
    return elegida


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--entrenar", nargs="*", default=[], choices=list(TAMANOS),
                    help="tamaños a entrenar (v6 = reentrenar v6 en Cronos para comparar en igualdad)")
    ap.add_argument("--semillas", nargs="+", type=int, default=[0, 1, 2])
    a = ap.parse_args()
    if a.entrenar:
        entrenar(a.entrenar, a.semillas)
    evaluar()
