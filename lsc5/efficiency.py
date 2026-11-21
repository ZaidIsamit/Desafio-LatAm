"""Medición de eficiencia por muestra (batch 1): FLOPs, parámetros y latencia.

Convención: 1 multiplicación-suma = 2 FLOPs. Se cuentan las capas Linear, GRU, convoluciones y
atención de las redes, las operaciones elementales del cálculo de features (estimación conservadora)
y, para los árboles, una comparación por nodo recorrido.
"""
from __future__ import annotations

import json
import pickle
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from .data import canon_of, load_all, preprocess
from .ensemble import predict_members
from .tabular import summarize
from .train import DEFAULT, build


def gru_flops(model: nn.Module, T: int) -> int:
    """GRUNet: Linear de entrada y atención por paso; cabeza una vez."""
    f = 0
    inp_lin = model.inp[1]
    f += 2 * inp_lin.in_features * inp_lin.out_features * T
    g = model.rnn
    dirs, h = (2 if g.bidirectional else 1), g.hidden_size
    for layer in range(g.num_layers):
        i = g.input_size if layer == 0 else h * dirs
        f += (3 * (2 * i * h + 2 * h * h) + 12 * h) * T * dirs
    f += 2 * model.att.in_features * T + 4 * model.att.in_features * T  # atención + suma ponderada
    head = model.head[1]
    f += 2 * head.in_features * head.out_features
    f += 3 * inp_lin.in_features * T  # estandarización
    f += 10 * 85 * 3 * T * getattr(model, "smooth", 0)  # suavizado temporal (si lo hay)
    return f


def feature_flops(T: int, n_features: int) -> int:
    """Estimación conservadora del cálculo de features: ~20 operaciones por feature y paso."""
    return 20 * n_features * T


def preprocess_flops(n_frames: int = 55) -> int:
    """Preprocesamiento por muestra (normalización, interpolación, canonicalización, remuestreo):
    ~30 operaciones por coordenada (85 puntos x 3) y fotograma; conservador."""
    return 30 * 85 * 3 * n_frames


def tree_stats(model, X: np.ndarray) -> dict:
    """Comparaciones medias por muestra (nodos recorridos) y nodos totales del bosque."""
    n_nodes = sum(e.tree_.node_count for e in model.estimators_)
    path = sum(e.decision_path(X).sum(1).mean() for e in model.estimators_)
    return dict(nodes=int(n_nodes), comparisons=float(path))


def nn_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def measure(models_dir: Path, Ps, Ms) -> dict:
    """Mide un ensamble guardado (members.json) sobre muestras de ejemplo (sólo entrenamiento)."""
    members = json.loads((models_dir / "members.json").read_text())
    n_frames = int(np.mean([len(p) for p in Ps]))
    rep = dict(members=[], total_flops=preprocess_flops(n_frames), total_params=0, total_tree_nodes=0)
    for mem in members:
        for sd in mem["seeds"]:
            f = models_dir / f"{mem['name']}_s{sd}"
            if mem["kind"] == "nn":
                cfg = {**DEFAULT, **mem["cfg"]}
                model = build(cfg)
                model.load_state_dict(torch.load(f.with_suffix(".pt"), weights_only=True))
                nf = model.norm.mean.numel()
                fl = gru_flops(model, cfg["T"]) + feature_flops(cfg["T"], nf)
                pr = nn_params(model)
                rep["members"].append(dict(model=f.name, flops=fl, params=pr))
                rep["total_flops"] += fl; rep["total_params"] += pr
            else:
                with open(f.with_suffix(".pkl"), "rb") as fh:
                    model = pickle.load(fh)
                X = summarize(Ps, Ms, groups=mem.get("groups"))
                st = tree_stats(model, X)
                fl = int(st["comparisons"]) + feature_flops(30, X.shape[1] // 7) + 7 * X.shape[1]
                rep["members"].append(dict(model=f.name, flops=fl, tree_nodes=st["nodes"],
                                           comparisons=st["comparisons"]))
                rep["total_flops"] += fl; rep["total_tree_nodes"] += st["nodes"]
    rep["gflops"] = rep["total_flops"] / 1e9
    return rep


def latency_ms(predict_fn, Ps, Ms, n: int = 50) -> float:
    """Latencia media por muestra con batch 1 (CPU), incluyendo features e inferencia."""
    t0 = time.perf_counter()
    for i in range(n):
        predict_fn([Ps[i]], [Ms[i]])
    return 1000 * (time.perf_counter() - t0) / n


def efficiency_report(models_dir: Path, samples, n_latency: int = 100) -> dict:
    """Informe de eficiencia del ensamble guardado, medido con muestras de ENTRENAMIENTO.

    Latencia: tiempo por muestra con batch 1 desde el .npy crudo (carga, preprocesamiento,
    features e inferencia de todos los miembros), en CPU con 1 hilo.
    """
    metodo = canon_of(json.loads((models_dir / "members.json").read_text()))
    Ps, Ms, _ = load_all(samples, metodo=metodo)
    rep = measure(models_dir, Ps, Ms)
    nn_params_total = rep["total_params"]
    # parámetros de los árboles: umbral + índice de feature por nodo interno, 5 probabilidades por hoja
    tree_params = 0
    for m in json.loads((models_dir / "members.json").read_text()):
        if m["kind"] == "tab":
            for sd in m["seeds"]:
                with open(models_dir / f"{m['name']}_s{sd}.pkl", "rb") as fh:
                    forest = pickle.load(fh)
                for e in forest.estimators_:
                    t = e.tree_
                    leaves = int((t.children_left == -1).sum())
                    tree_params += int(2 * (t.node_count - leaves) + t.n_classes[0] * leaves)
    torch.set_num_threads(1)
    t0 = time.perf_counter()
    for s in samples[:n_latency]:
        P, M, _ = preprocess(np.load(s.path, allow_pickle=False), metodo=metodo)
        predict_members([P], [M], models_dir)
    lat = 1000 * (time.perf_counter() - t0) / min(n_latency, len(samples))
    return dict(gflops_per_sample=rep["gflops"], nn_params=nn_params_total, tree_params=tree_params,
                total_params=nn_params_total + tree_params, tree_nodes=rep["total_tree_nodes"],
                latency_ms_batch1_cpu_1thread=lat, members=rep["members"])
