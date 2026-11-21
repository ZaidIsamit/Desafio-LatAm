"""Pruebas automáticas de las propiedades de las que depende la generalización a una persona nueva.

No requieren el dataset: usan clips sintéticos con el formato de MediaPipe Holistic (T, 1662).
Ejecutar desde la raíz del repositorio:   python -m pytest -q pruebas/tests
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from lsc5.data import (CLASSES, FACE_MID, K, MIRROR_PERM, O_FACE, O_LH, O_RH, canon_of,  # noqa: E402
                       dominant_is_left, mirror, preprocess)
from lsc5.efficiency import feature_flops, gru_flops, nn_params  # noqa: E402
from lsc5.ensemble import fit_members, predict_members, validate_submission  # noqa: E402
from lsc5.features import frame_features, n_features  # noqa: E402
from lsc5.train import DEFAULT, build, predict_proba, train_model  # noqa: E402
from train_final import FINAL, TAMANOS, miembros  # noqa: E402

# Pares izquierda/derecha de los 33 puntos de MediaPipe Pose
POSE_LR = [(1, 4), (2, 5), (3, 6), (7, 8), (9, 10), (11, 12), (13, 14), (15, 16), (17, 18),
           (19, 20), (21, 22), (23, 24), (25, 26), (27, 28), (29, 30), (31, 32)]
LH, RH = slice(1536, 1599), slice(1599, 1662)


def clip(rng, T=40, sign=0, dominante="der", ruido=0.0):
    """Clip sintético: la mano dominante describe una trayectoria propia de la seña; la otra, en reposo.

    El rostro se coloca sobre la línea media (x = 0,5) para que sea simétrico ante el espejo.
    """
    x = np.zeros((T, 1662), np.float32)
    pose = np.zeros((T, 33, 4), np.float32)
    pose[..., 3] = 1.0
    pose[:, :, :2] = [0.5, 0.6]
    pose[:, 0, :2] = [0.5, 0.35]
    pose[:, 11, :2], pose[:, 12, :2] = [0.56, 0.55], [0.44, 0.55]   # hombros izq. / der. (vista frontal)
    pose[:, 13, :2], pose[:, 14, :2] = [0.58, 0.68], [0.42, 0.68]
    pose[:, 15, :2], pose[:, 16, :2] = [0.58, 0.80], [0.42, 0.80]
    x[:, :132] = pose.reshape(T, -1)
    face = np.zeros((468, 3), np.float32)
    face[:, 0] = 0.5
    face[:, 1] = np.linspace(0.25, 0.42, 468)
    x[:, 132:1536] = np.tile(face.reshape(-1), (T, 1))
    t = np.linspace(0, 1, T)
    forma = rng.normal(0, 0.012, (21, 3)).astype(np.float32)
    forma[0] = 0
    activa = np.zeros((T, 21, 3), np.float32)
    traj = np.stack([0.42 + 0.06 * np.cos(2 * np.pi * t * (sign + 1)), 0.45 + 0.06 * np.sin(2 * np.pi * t * (sign + 1))], 1)
    activa[:, :, :2] = traj[:, None] + forma[None, :, :2] * (1 + 0.3 * sign)
    reposo = np.zeros((T, 21, 3), np.float32)
    reposo[:, :, :2] = np.array([0.6, 0.85]) + forma[None, :, :2]
    if ruido:
        activa[:, :, :2] += rng.normal(0, ruido, activa[:, :, :2].shape)
        reposo[:, :, :2] += rng.normal(0, ruido, reposo[:, :, :2].shape)
    # En MediaPipe la mano "derecha" del firmante aparece a la izquierda de la imagen (x menor)
    x[:, RH], x[:, LH] = activa.reshape(T, -1), reposo.reshape(T, -1)
    if dominante == "izq":
        x = espejo_crudo(x)
    return x


def espejo_crudo(raw):
    """Refleja un clip crudo de MediaPipe: x -> 1 - x, intercambio de puntos simétricos y de manos."""
    r = raw.copy()
    T = len(r)
    pose = r[:, :132].reshape(T, 33, 4)
    pose[..., 0] = 1 - pose[..., 0]
    for a, b in POSE_LR:
        pose[:, [a, b]] = pose[:, [b, a]]
    face = r[:, 132:1536].reshape(T, 468, 3)
    face[..., 0] = 1 - face[..., 0]
    lh, rh = r[:, LH].reshape(T, 21, 3).copy(), r[:, RH].reshape(T, 21, 3).copy()
    for h in (lh, rh):
        pres = np.abs(h).sum((1, 2)) > 0
        h[pres, :, 0] = 1 - h[pres, :, 0]
    r[:, LH], r[:, RH] = rh.reshape(T, -1), lh.reshape(T, -1)
    return r


# --------------------------------------------------------------------------------------------
# Preprocesamiento
# --------------------------------------------------------------------------------------------

def test_preprocesamiento_determinista():
    raw = clip(np.random.default_rng(0))
    a, b = preprocess(raw, metodo="centroide"), preprocess(raw.copy(), metodo="centroide")
    assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1]) and a[2] == b[2]


def test_permutacion_de_espejo_es_involucion():
    assert np.array_equal(MIRROR_PERM[MIRROR_PERM], np.arange(K))
    P = np.random.default_rng(1).normal(size=(10, K, 3)).astype(np.float32)
    M = np.random.default_rng(2).integers(0, 2, (10, 2)).astype(np.float32)
    P2, M2 = mirror(*mirror(P, M))
    assert np.allclose(P2, P) and np.array_equal(M2, M)


@pytest.mark.parametrize("metodo", ["muneca", "centroide"])
def test_canonicalizacion_invariante_a_la_mano_dominante(metodo):
    """Un firmante zurdo y uno diestro que hacen la misma seña producen la misma representación."""
    rng = np.random.default_rng(3)
    for sign in range(5):
        diestro = clip(rng, sign=sign)
        zurdo = espejo_crudo(diestro)
        Pd, Md, refl_d = preprocess(diestro, metodo=metodo)
        Pz, Mz, refl_z = preprocess(zurdo, metodo=metodo)
        assert not refl_d and refl_z
        # pose, manos y línea media del rostro: idénticos (los pares del rostro sintético no son simétricos)
        idx = np.r_[0:O_FACE + len(FACE_MID), O_LH:K]
        assert np.allclose(Pd[:, idx], Pz[:, idx], atol=1e-5) and np.array_equal(Md, Mz)
        # y lo que efectivamente ve el modelo final: sus 370 features por fotograma
        groups = miembros()[0]["cfg"]["groups"]
        Fd = frame_features(torch.from_numpy(Pd)[None], torch.from_numpy(Md)[None], groups)
        Fz = frame_features(torch.from_numpy(Pz)[None], torch.from_numpy(Mz)[None], groups)
        # (la forma se divide por el tamaño de la palma, diminuto en el clip sintético: amplifica el redondeo)
        assert torch.allclose(Fd, Fz, atol=1e-3)


def test_canonicalizacion_centroide_robusta_al_temblor():
    """La regla v7 (centroide) no se invierte con temblor fuerte de los puntos (2 % del ancho de imagen)."""
    rng = np.random.default_rng(4)
    for dominante in ("der", "izq"):
        aciertos = sum(preprocess(clip(rng, sign=s % 5, dominante=dominante, ruido=0.02), metodo="centroide")[2]
                       == (dominante == "izq") for s in range(30))
        assert aciertos >= 29, (dominante, aciertos)


def test_metodo_de_canonicalizacion_desconocido():
    P = np.zeros((5, K, 3), np.float32); M = np.ones((5, 2), np.float32)
    with pytest.raises(ValueError):
        dominant_is_left(P, M, "otro")


def test_mano_ausente_queda_en_cero_y_enmascarada():
    raw = clip(np.random.default_rng(5))          # diestro: no se refleja, la mano izquierda queda en su lugar
    raw[10:30, LH] = 0     # la mano en reposo se pierde 20 fotogramas (hueco largo: no se interpola)
    raw[33:36, LH] = 0     # hueco corto (3 fotogramas): sí se interpola
    P, M, refl = preprocess(raw, metodo="centroide")
    assert not refl
    assert (M[10:30, 0] == 0).all() and np.abs(P[10:30, O_LH:O_RH]).sum() == 0
    assert (M[33:36, 0] == 1).all() and np.abs(P[33:36, O_LH:O_RH]).sum() > 0


# --------------------------------------------------------------------------------------------
# Modelo, costo y configuración
# --------------------------------------------------------------------------------------------

def test_modelo_final_es_v7_con_centroide():
    mem = miembros()
    assert FINAL == "v7" and len(mem) == 1 and mem[0]["seeds"] == [0]
    assert canon_of(mem) == "centroide" and canon_of(mem[0]["cfg"]) == "centroide"
    assert canon_of({}) == "muneca"   # configuraciones antiguas (v6) conservan su método


def test_costo_del_modelo_final():
    """Los números de desempate informados: 99.430 parámetros y 8,19 MFLOPs de red por muestra."""
    cfg = {**DEFAULT, **miembros()[0]["cfg"]}
    m = build(cfg)
    assert nn_params(m) == 99_430
    assert m.norm.mean.numel() == n_features(cfg["groups"]) == 370
    assert gru_flops(m, cfg["T"]) + feature_flops(cfg["T"], 370) == 8_191_920


def test_todas_las_variantes_se_construyen():
    for base in TAMANOS:
        for v in (base, f"{base}_ens2"):
            cfg = {**DEFAULT, **miembros(v)[0]["cfg"]}
            m = build(cfg)
            P = torch.zeros(2, cfg["T"], K, 3); M = torch.ones(2, cfg["T"], 2)
            assert m(P, M).shape == (2, 5)
    with pytest.raises(ValueError):
        miembros("inexistente")


def test_features_finitas_con_manos_ausentes():
    P = torch.zeros(3, 40, K, 3); M = torch.zeros(3, 40, 2)
    assert torch.isfinite(frame_features(P, M, miembros()[0]["cfg"]["groups"])).all()


# --------------------------------------------------------------------------------------------
# Entrenamiento, inferencia y entrega
# --------------------------------------------------------------------------------------------

def _datos(n_por_clase=4, seed=6):
    rng = np.random.default_rng(seed)
    Ps, Ms, y = [], [], []
    for c in range(5):
        for i in range(n_por_clase):
            P, M, _ = preprocess(clip(rng, sign=c, dominante="izq" if i % 2 else "der"), metodo="centroide")
            Ps.append(P); Ms.append(M); y.append(c)
    return Ps, Ms, np.array(y)


def test_entrenamiento_reproducible_y_probabilidades_validas():
    Ps, Ms, y = _datos()
    cfg = {**miembros()[0]["cfg"], "epochs": 2}
    a = train_model(Ps, Ms, y, cfg, seed=0)
    b = train_model(Ps, Ms, y, cfg, seed=0)
    for (ka, va), (kb, vb) in zip(a.state_dict().items(), b.state_dict().items()):
        assert ka == kb and torch.equal(va, vb), ka
    pr = predict_proba(a, Ps, Ms)
    assert pr.shape == (len(y), 5) and np.allclose(pr.sum(1), 1, atol=1e-5)


def test_pesos_guardados_registran_la_canonicalizacion(tmp_path):
    Ps, Ms, y = _datos(n_por_clase=2)
    mem = miembros()
    mem[0]["cfg"] = {**mem[0]["cfg"], "epochs": 1}
    fit_members(Ps, Ms, y, mem, tmp_path, verbose=False, reuse=False)
    guardado = json.loads((tmp_path / "members.json").read_text())
    assert canon_of(guardado) == "centroide"
    pr = predict_members(Ps[:3], Ms[:3], tmp_path)
    assert pr.shape == (3, 5)


def test_validacion_de_la_entrega(tmp_path):
    plantilla = tmp_path / "plantilla.csv"
    plantilla.write_text("video_id,predicted_sign\na,\nb,\n", encoding="utf-8")

    def escribir(filas):
        f = tmp_path / "sub.csv"
        with open(f, "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh); w.writerow(["video_id", "predicted_sign"]); w.writerows(filas)
        return f

    validate_submission(escribir([["a", CLASSES[0]], ["b", CLASSES[4]]]), plantilla)
    for malas in ([["a", CLASSES[0]], ["a", CLASSES[1]]],      # duplicado
                  [["a", CLASSES[0]]],                         # falta un id
                  [["a", CLASSES[0]], ["b", "Café"]]):          # etiqueta inválida
        with pytest.raises(AssertionError):
            validate_submission(escribir(malas), plantilla)


def test_entrega_oficial_valida_si_hay_dataset():
    """Si el dataset está disponible, la entrega versionada cumple el formato de la plantilla."""
    from lsc5.data import find_dataset
    try:
        _, test_dir = find_dataset()
    except FileNotFoundError:
        pytest.skip("dataset no disponible")
    validate_submission(ROOT / "entregables" / "submission.csv", test_dir / "submission_template.csv")
    assert canon_of(json.loads((ROOT / "outputs" / "models" / "members.json").read_text())) == "centroide"
