"""Robustez comparada entre variantes: LOSO (semilla 0) bajo perturbaciones de los landmarks crudos.

Cada condición usa la MISMA perturbación (misma semilla) para todas las variantes, así las
diferencias se deben al modelo y no al azar. Solo datos de entrenamiento.

Regla de adopción (fijada antes de ver resultados): una variante reemplaza a v6 si
  (a) su validación exigente media (barrido_cronos.py) no cae más de 0,10 puntos frente a v6, y
  (b) mejora en >= 1 punto la accuracy media con ruido 0,005 y 0,01;
entre las que cumplan, gana la de mayor robustez media.

Uso: python pruebas/experimentos/robustez_variantes.py v6 ruido2 suave ...
Salida: pruebas/experimentos/robustez/resultados.json (se acumula entre ejecuciones)
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from lsc5.analysis import perturb  # noqa: E402
from lsc5.data import canon_of, cpu_threads, find_dataset, list_train, preprocess  # noqa: E402
from lsc5.train import DEFAULT, build, predict_proba, train_model  # noqa: E402
from train_final import miembros  # noqa: E402

OUT = ROOT / "pruebas" / "experimentos" / "robustez"
ASPECT = 1920 / 1080
# brazo izquierdo / derecho de MediaPipe Pose: hombro, codo, muñeca y puntos de la mano en la pose
ARMS = (dict(sh=11, el=13, wr=15, extra=(17, 19, 21), hand=slice(1536, 1599)),
        dict(sh=12, el=14, wr=16, extra=(18, 20, 22), hand=slice(1599, 1662)))


def _views(raw):
    T = len(raw)
    return raw[:, :132].reshape(T, 33, 4), raw[:, 132:1536].reshape(T, 468, 3)


def _hand(raw, sl):
    return raw[:, sl].reshape(len(raw), 21, 3)


def perturb_extra(raw: np.ndarray, kind: str, lv: float, rng) -> np.ndarray:
    """Variaciones anatómicas y de calidad de detección (iluminación), sobre los landmarks crudos.

    Se opera en coordenadas isotrópicas (x * 16/9). Las manos no detectadas (ceros) quedan en cero.
    """
    raw = raw.copy()
    pose, face = _views(raw)
    T = len(raw)

    def iso(a):  # vista (…, 2) isotrópica -> función para escribir de vuelta
        return np.stack([a[..., 0] * ASPECT, a[..., 1]], -1)

    def put(a, xy):
        a[..., 0], a[..., 1] = xy[..., 0] / ASPECT, xy[..., 1]

    if kind == "brazos":  # largo de brazo y antebrazo x lv; la mano se traslada con la muñeca
        for arm in ARMS:
            sh, el, wr = (iso(pose[:, arm[k], :2]) for k in ("sh", "el", "wr"))
            el2 = sh + lv * (el - sh)
            wr2 = el2 + lv * (wr - el)
            d_el, d_wr = el2 - el, wr2 - wr
            put(pose[:, arm["el"], :2], el2); put(pose[:, arm["wr"], :2], wr2)
            for e in arm["extra"]:
                put(pose[:, e, :2], iso(pose[:, e, :2]) + d_wr)
            h = _hand(raw, arm["hand"]); pres = np.abs(h).sum((1, 2)) > 0
            hx = iso(h[..., :2]) + d_wr[:, None]
            put(h[..., :2], np.where(pres[:, None, None], hx, iso(h[..., :2])))
    elif kind == "manos_tamano":  # tamaño de la mano x lv alrededor de su muñeca
        for arm in ARMS:
            h = _hand(raw, arm["hand"]); pres = np.abs(h).sum((1, 2)) > 0
            hx = iso(h[..., :2]); w = hx[:, :1]
            put(h[..., :2], np.where(pres[:, None, None], w + lv * (hx - w), hx))
    elif kind == "hombros":  # ancho de hombros x lv; cada brazo y su mano se mueven con su hombro
        mid = (iso(pose[:, 11, :2]) + iso(pose[:, 12, :2])) / 2
        for arm in ARMS:
            sh = iso(pose[:, arm["sh"], :2])
            d = (mid + lv * (sh - mid)) - sh
            for e in (arm["sh"], arm["el"], arm["wr"]) + arm["extra"]:
                put(pose[:, e, :2], iso(pose[:, e, :2]) + d)
            h = _hand(raw, arm["hand"]); pres = np.abs(h).sum((1, 2)) > 0
            put(h[..., :2], np.where(pres[:, None, None], iso(h[..., :2]) + d[:, None], iso(h[..., :2])))
    elif kind == "cabeza":  # cabeza (rostro y puntos 0-10 de la pose) desplazada lv en y (alto de imagen)
        fp = np.abs(face).sum(-1) > 0
        face[..., 1] += lv * fp
        pose[:, :11, 1] += lv
    elif kind == "temblor":  # temblor correlado en el tiempo (paseo aleatorio suavizado), desvío lv
        for a in [pose[:, :, :2]] + [_hand(raw, arm["hand"])[..., :2] for arm in ARMS]:
            pres = np.abs(a).sum(-1) > 0
            c = np.cumsum(rng.normal(0, 1, (T + 6,) + a.shape[1:]), 0)
            n = (c[6:] - c[:-6]) / np.sqrt(6)  # suma móvil de 6 pasos: desvío 1, correlado en el tiempo
            a += lv * n * pres[..., None]
    elif kind == "dedos":  # ruido solo en los 21 puntos de cada mano (dedos mal ubicados), desvío lv
        for arm in ARMS:
            h = _hand(raw, arm["hand"]); pres = np.abs(h).sum(-1) > 0
            h[..., :2] += rng.normal(0, lv, h[..., :2].shape) * pres[..., None]
    elif kind == "rafagas":  # cada mano se pierde en un tramo continuo de fracción lv del clip
        for arm in ARMS:
            L = int(round(lv * T)); s = int(rng.integers(0, T - L + 1))
            raw[s:s + L, arm["hand"]] = 0
    return raw


CONDICIONES = [("limpio", 0.0), ("ruido", 0.005), ("ruido", 0.01), ("ruido", 0.02),
               ("manos_perdidas", 0.5), ("rotacion", 20.0), ("velocidad", 2.0),
               # anatomía
               ("brazos", 0.85), ("brazos", 1.15), ("manos_tamano", 0.8), ("manos_tamano", 1.25),
               ("hombros", 0.85), ("hombros", 1.15), ("cabeza", -0.04), ("cabeza", 0.04),
               # calidad de detección (iluminación)
               ("temblor", 0.005), ("temblor", 0.01), ("dedos", 0.003), ("dedos", 0.006), ("rafagas", 0.4)]
EXTRA = {"brazos", "manos_tamano", "hombros", "cabeza", "temblor", "dedos", "rafagas"}

if __name__ == "__main__":
    torch.set_num_threads(cpu_threads())
    OUT.mkdir(parents=True, exist_ok=True)
    S = list_train(find_dataset()[0])
    y = np.array([s.label for s in S]); sg = np.array([s.signer for s in S])
    raws = [np.load(s.path, allow_pickle=False).astype(np.float32) for s in S]
    # perturbaciones idénticas para todas las variantes (misma semilla por condición)
    crudos = {}
    for c, (kind, lv) in enumerate(CONDICIONES):
        rng = np.random.default_rng(1000 + c)
        fn = perturb_extra if kind in EXTRA else perturb
        crudos[f"{kind}_{lv}"] = raws if kind == "limpio" else [fn(raw, kind, lv, rng) for raw in raws]
    por_metodo = {}

    def datos_de(metodo):
        if metodo not in por_metodo:
            d = {}
            for key, rs in crudos.items():
                pre = [preprocess(r, metodo=metodo) for r in rs]
                d[key] = ([p[0] for p in pre], [p[1] for p in pre])
            por_metodo[metodo] = d
        return por_metodo[metodo]

    fres = OUT / "resultados.json"
    res = json.loads(fres.read_text()) if fres.exists() else {}
    for v in sys.argv[1:]:
        cfg = {**DEFAULT, **miembros(v)[0]["cfg"]}
        datos = datos_de(canon_of(cfg))
        Ps, Ms = datos["limpio_0.0"]
        t0 = time.time()
        models = {}
        for s in sorted(set(sg)):
            f = OUT / f"{v}_{s}.pt"
            tr = np.flatnonzero(sg != s)
            if f.exists():
                m = build(cfg); m.load_state_dict(torch.load(f, weights_only=True)); m.eval()
            else:
                m = train_model([Ps[i] for i in tr], [Ms[i] for i in tr], y[tr], cfg, seed=0)
                torch.save(m.state_dict(), f)
            models[s] = m
        r = {}
        for key, (Pc, Mc) in datos.items():
            ok = np.zeros(len(y), bool)
            for s, m in models.items():
                va = np.flatnonzero(sg == s)
                ok[va] = predict_proba(m, [Pc[i] for i in va], [Mc[i] for i in va], cfg["T"]).argmax(1) == y[va]
            r[key] = float(100 * ok.mean())
        r["ruido_medio"] = (r["ruido_0.005"] + r["ruido_0.01"]) / 2
        anat = [k for k in r if k.split("_")[0] in ("brazos", "manos", "hombros", "cabeza") and k != "manos_perdidas_0.5"]
        ilum = [k for k in r if k.split("_")[0] in ("temblor", "dedos", "rafagas", "ruido") and k != "ruido_medio"]
        r["anatomia_media"] = float(np.mean([r[k] for k in anat]))
        r["iluminacion_media"] = float(np.mean([r[k] for k in ilum]))
        r["robustez_global"] = float(np.mean([r[f"{k}_{l}"] for k, l in CONDICIONES if k != "limpio"]))
        res[v] = r
        fres.write_text(json.dumps(res, indent=1), encoding="utf-8")
        print(f"{v:14s} " + " · ".join(f"{k} {x:.2f}" for k, x in r.items()) + f" ({time.time()-t0:.0f}s)", flush=True)
