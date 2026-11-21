"""Carga de landmarks LSC5 y preprocesamiento determinista por muestra.

Todo lo que ocurre aquí depende únicamente de la muestra individual (no se estima
ninguna estadística sobre un conjunto), de modo que es legítimo aplicarlo tal cual a
cada muestra de test durante la inferencia.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

CLASSES = ["sign_01", "sign_02", "sign_03", "sign_04", "sign_05"]
CLASS_NAMES = ["Café", "Aromática", "Hola", "Qué necesitas", "Con gusto"]

# Disposición del vector de 1.662 valores por fotograma (MediaPipe Holistic)
POSE_SL, FACE_SL, LH_SL, RH_SL = slice(0, 132), slice(132, 1536), slice(1536, 1599), slice(1599, 1662)
ASPECT = 1920 / 1080  # todos los videos son 1920x1080 -> coordenadas isotrópicas

# Subconjunto de puntos utilizado ------------------------------------------------
POSE_IDX = [0, 11, 12, 13, 14, 15, 16]          # nariz, hombros, codos, muñecas
POSE_PAIRS = [(11, 12), (13, 14), (15, 16)]
FACE_MID = [0, 1, 4, 10, 13, 14, 17, 152]        # línea media del rostro
FACE_PAIRS = [(61, 291), (78, 308), (81, 311), (178, 402), (33, 263), (133, 362),
              (159, 386), (145, 374), (70, 300), (105, 334), (107, 336), (234, 454),
              (58, 288), (172, 397)]
FACE_IDX = FACE_MID + [a for a, _ in FACE_PAIRS] + [b for _, b in FACE_PAIRS]

N_POSE, N_FACE, N_HAND = len(POSE_IDX), len(FACE_IDX), 21
O_POSE, O_FACE = 0, N_POSE
O_LH = N_POSE + N_FACE
O_RH = O_LH + N_HAND
K = O_RH + N_HAND  # 85 puntos


def _mirror_perm() -> np.ndarray:
    """Permutación de los K puntos al reflejar horizontalmente (izq <-> der)."""
    perm = np.arange(K)
    pos = {p: i for i, p in enumerate(POSE_IDX)}
    for a, b in POSE_PAIRS:
        perm[pos[a]], perm[pos[b]] = pos[b], pos[a]
    fpos = {p: O_FACE + i for i, p in enumerate(FACE_IDX)}
    for a, b in FACE_PAIRS:
        perm[fpos[a]], perm[fpos[b]] = fpos[b], fpos[a]
    perm[O_LH:O_RH], perm[O_RH:K] = np.arange(O_RH, K), np.arange(O_LH, O_RH)
    return perm


MIRROR_PERM = _mirror_perm()
# índices (dentro de los K puntos) usados con frecuencia
I_NOSE, I_LSH, I_RSH, I_LWR, I_RWR = 0, 1, 2, 5, 6
I_MOUTH = O_FACE + FACE_MID.index(13)
I_CHIN = O_FACE + FACE_MID.index(152)
I_FOREHEAD = O_FACE + FACE_MID.index(10)


@dataclass
class Sample:
    video_id: str
    path: str
    label: int = -1        # -1 = desconocida (test)
    signer: str = ""
    view: str = ""
    camera: str = ""


def find_dataset(base: str | Path | None = None) -> tuple[Path, Path]:
    """Ubica (TRAIN_DIR, TEST_DIR) sin depender de cómo se descomprimió el dataset.

    TRAIN_DIR contiene landmarks/sign_01..05/*.npy; TEST_DIR contiene landmarks/*.npy y
    submission_template.csv. Busca en `base`, $LSC5_DATA, ./Dataset y ~/Dataset (servidor Cronos).
    """
    cands = [base, os.environ.get("LSC5_DATA"), "Dataset", Path.home() / "Dataset"]
    for c in cands:
        if not c or not Path(c).expanduser().is_dir():
            continue
        root = Path(c).expanduser()
        tr = sorted(p.parent.parent for p in root.glob("**/landmarks/sign_01") if p.is_dir())
        te = sorted(p.parent for p in root.glob("**/submission_template.csv") if (p.parent / "landmarks").is_dir())
        if tr and te:
            return tr[0], te[0]
    raise FileNotFoundError("No se encontró el dataset (landmarks/sign_01 y submission_template.csv). "
                            "Descomprime Train.zip/Test.zip o indica la carpeta con LSC5_DATA=/ruta.")


def cpu_threads(default_max: int = 8) -> int:
    """Hilos de CPU a usar: los asignados por Slurm si existen (Cronos: máx. 4), si no hasta default_max."""
    for var in ("SLURM_CPUS_PER_TASK", "LSC5_THREADS"):
        if os.environ.get(var, "").isdigit():
            return max(1, int(os.environ[var]))
    return max(1, min(default_max, os.cpu_count() or 1))


def list_train(root: str | Path) -> list[Sample]:
    root = Path(root)
    out = []
    for ci, c in enumerate(CLASSES):
        for f in sorted((root / "landmarks" / c).glob("*.npy")):
            s, m, v, cam, _ = f.stem.split("_")
            assert int(s[1:]) == ci + 1, f
            out.append(Sample(f.stem, str(f), ci, m, v, cam))
    return out


def list_test(root: str | Path, template_csv: str | Path) -> list[Sample]:
    """Lista las muestras de test en el orden de submission_template.csv."""
    import csv
    root = Path(root)
    with open(template_csv, newline="", encoding="utf-8") as fh:
        ids = [r["video_id"] for r in csv.DictReader(fh)]
    return [Sample(i, str(root / "landmarks" / f"{i}.npy")) for i in ids]


def _interp_gaps(arr: np.ndarray, present: np.ndarray, max_gap: int = 6) -> tuple[np.ndarray, np.ndarray]:
    """Interpola linealmente huecos internos cortos de una mano no detectada."""
    T = len(present)
    idx = np.flatnonzero(present)
    if len(idx) < 2:
        return arr, present
    arr, present = arr.copy(), present.copy()
    for a, b in zip(idx[:-1], idx[1:]):
        if 1 < b - a <= max_gap + 1:
            w = (np.arange(a + 1, b) - a) / (b - a)
            arr[a + 1:b] = arr[a][None] * (1 - w[:, None, None]) + arr[b][None] * w[:, None, None]
            present[a + 1:b] = True
    return arr, present


def preprocess(raw: np.ndarray, canonicalize: bool = True, metodo: str = "muneca") -> tuple[np.ndarray, np.ndarray, bool]:
    """(T, 1662) -> P (T, K, 3) normalizado al cuerpo, mask (T, 2) de manos [izq, der].

    1. Coordenadas isotrópicas (x * 16/9).
    2. Origen = punto medio de hombros (mediana temporal); escala = ancho de hombros.
    3. Huecos cortos de manos interpolados; manos ausentes quedan en 0 con mask=0.
    4. Si canonicalize: se refleja la muestra para que la mano dominante quede
       siempre como mano 'derecha' (M02 firma con la izquierda y M03/M04 con la derecha).
    """
    raw = np.asarray(raw, dtype=np.float32)
    T = raw.shape[0]
    pose = raw[:, POSE_SL].reshape(T, 33, 4)[:, POSE_IDX, :3]
    face = raw[:, FACE_SL].reshape(T, 468, 3)[:, FACE_IDX]
    lh = raw[:, LH_SL].reshape(T, 21, 3)
    rh = raw[:, RH_SL].reshape(T, 21, 3)
    lp = np.abs(lh).sum((1, 2)) > 0
    rp = np.abs(rh).sum((1, 2)) > 0
    face_p = np.abs(face).sum((1, 2)) > 0

    P = np.concatenate([pose, face, lh, rh], 1).copy()
    P[..., 0] *= ASPECT
    # z: la pose de MediaPipe es poco fiable en z -> se descarta; manos/rostro relativos
    P[:, O_POSE:O_FACE, 2] = 0.0
    P[:, O_LH:O_RH, 2] -= P[:, O_LH:O_LH + 1, 2]
    P[:, O_RH:K, 2] -= P[:, O_RH:O_RH + 1, 2]
    P[:, O_FACE:O_LH, 2] -= P[:, O_FACE + 1:O_FACE + 2, 2]  # relativo a punta de nariz
    P[:, O_FACE:O_LH, 2] *= ASPECT

    center = np.median((P[:, I_LSH, :2] + P[:, I_RSH, :2]) / 2, axis=0)
    scale = float(np.median(np.linalg.norm(P[:, I_LSH, :2] - P[:, I_RSH, :2], axis=1)))
    scale = max(scale, 1e-3)
    P[..., :2] -= center
    P /= scale
    P[:, O_LH:O_RH][~lp] = 0
    P[:, O_RH:K][~rp] = 0
    if (~face_p).any() and face_p.any():  # rostro perdido: copiar el más cercano
        good = np.flatnonzero(face_p)
        for t in np.flatnonzero(~face_p):
            P[t, O_FACE:O_LH] = P[good[np.argmin(np.abs(good - t))], O_FACE:O_LH]

    P[:, O_LH:O_RH], lp = _interp_gaps(P[:, O_LH:O_RH], lp)
    P[:, O_RH:K], rp = _interp_gaps(P[:, O_RH:K], rp)
    mask = np.stack([lp, rp], 1).astype(np.float32)

    mirrored = False
    if canonicalize and dominant_is_left(P, mask, metodo):
        P, mask = mirror(P, mask)
        mirrored = True
    return P.astype(np.float32), mask, mirrored


CANON_METODOS = ("muneca", "centroide")


def dominant_is_left(P: np.ndarray, mask: np.ndarray, metodo: str = "muneca") -> bool:
    """Mano dominante = la más detectada, que más recorre y que más alto trabaja.

    puntaje = 2*fracción_detectada + recorrido + 2*altura_media
    (en unidades de ancho de hombros; y crece hacia abajo). Se usan los landmarks
    de la mano y no la muñeca de la pose porque ésta es muy ruidosa en la vista lateral.

    metodo="muneca" (v6): recorrido del punto de la muñeca. Acierta la lateralidad conocida en
      1.114/1.125, pero el temblor de los landmarks infla el recorrido y con ruido de 2 % del ancho
      de imagen baja a 1.053/1.125.
    metodo="centroide" (v7): recorrido del centroide de los 21 puntos de la mano en los fotogramas
      con detección. Promediar 21 puntos cancela el temblor: 1.115/1.125 en limpio y >= 1.111/1.125
      con ruido, temblor, variaciones anatómicas y rotación de cámara.
    """
    if metodo not in CANON_METODOS:
        raise ValueError(f"metodo de canonicalización desconocido: {metodo}")

    def score(h, sl):
        m = mask[:, h] > 0
        if not m.any():
            return -np.inf
        hand = P[:, sl, :2]
        if metodo == "centroide":
            c = hand[m].mean(1)
            path = np.sum(np.linalg.norm(np.diff(c, axis=0), axis=1))
        else:
            path = np.sum(np.linalg.norm(np.diff(hand[:, 0], axis=0), axis=1) * (m[1:] & m[:-1]))
        height = -hand[m, :, 1].mean()
        return 2 * m.mean() + path + 2 * height
    return score(0, slice(O_LH, O_RH)) > score(1, slice(O_RH, K))


def mirror(P: np.ndarray, mask: np.ndarray):
    """Reflejo horizontal en el marco corporal (x -> -x, intercambio izq/der)."""
    Q = P[:, MIRROR_PERM].copy()
    Q[..., 0] *= -1
    return Q, mask[:, ::-1].copy()


def canon_of(cfg_or_members) -> str:
    """Método de canonicalización de una configuración o de un members.json (por defecto el de v6)."""
    if isinstance(cfg_or_members, list):
        ms = {m.get("cfg", {}).get("canon", "muneca") for m in cfg_or_members}
        assert len(ms) == 1, f"miembros con distinta canonicalización: {ms}"
        return ms.pop()
    return (cfg_or_members or {}).get("canon", "muneca")


def load_all(samples: list[Sample], canonicalize: bool = True, metodo: str = "muneca"):
    Ps, Ms, mir = [], [], []
    for s in samples:
        P, M, m = preprocess(np.load(s.path, allow_pickle=False), canonicalize, metodo)
        Ps.append(P); Ms.append(M); mir.append(m)
    return Ps, Ms, np.array(mir)


def resample(P: np.ndarray, M: np.ndarray, T: int, start: float = 0.0, end: float = 1.0, gamma: float = 1.0):
    """Remuestreo temporal lineal a T fotogramas del segmento [start, end] (fracciones).

    gamma != 1 deforma el tiempo de forma no lineal (acelera el inicio o el final de la seña).
    """
    n = len(P)
    u = np.linspace(0.0, 1.0, T) ** gamma
    t = (start + (end - start) * u) * (n - 1)
    i0 = np.floor(t).astype(int).clip(0, n - 1)
    i1 = (i0 + 1).clip(0, n - 1)
    w = (t - i0).astype(np.float32)
    Pr = P[i0] * (1 - w)[:, None, None] + P[i1] * w[:, None, None]
    # si alguno de los dos extremos no tiene mano, usar el disponible
    for h, sl in ((0, slice(O_LH, O_RH)), (1, slice(O_RH, K))):
        a, b = M[i0, h] > 0, M[i1, h] > 0
        only0, only1 = a & ~b, b & ~a
        Pr[only0, sl] = P[i0[only0], sl]
        Pr[only1, sl] = P[i1[only1], sl]
    return Pr, np.maximum(M[i0], M[i1])
