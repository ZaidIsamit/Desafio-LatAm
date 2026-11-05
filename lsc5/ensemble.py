"""Ensamble final: entrenamiento con los 3 firmantes públicos, guardado de pesos e inferencia."""
from __future__ import annotations

import csv
import json
import pickle
from pathlib import Path

import numpy as np
import torch

from .data import CLASSES, list_test, load_all
from .tabular import make_tabular, summarize
from .train import DEFAULT, build, predict_proba, train_model


def fit_members(Ps, Ms, y, members, out_dir: Path, verbose=True, reuse=True):
    """members: lista de dicts {name, kind: 'nn'|'tab', cfg|tab, seeds, weight}.

    reuse=True: si ya existe el peso de un miembro/semilla entrenado con exactamente
    la misma configuración y los mismos datos (registrado en el .json gemelo), se reutiliza.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    signature = dict(n=len(y), y_sum=int(np.sum(y)), lens=int(sum(len(p) for p in Ps)))
    for mem in members:
        for sd in mem["seeds"]:
            f = out_dir / f"{mem['name']}_s{sd}"
            if mem["kind"] == "nn":
                cfg = {**DEFAULT, **mem["cfg"]}
                meta = json.dumps(dict(cfg=cfg, seed=sd, data=signature), sort_keys=True)
                if reuse and f.with_suffix(".pt").exists() and f.with_suffix(".json").exists() \
                        and f.with_suffix(".json").read_text() == meta:
                    if verbose:
                        print("  reutilizado", f.name, flush=True)
                    continue
                model = train_model(Ps, Ms, y, cfg, seed=sd)
                torch.save(model.state_dict(), f.with_suffix(".pt"))
                f.with_suffix(".json").write_text(meta)
            else:
                model = make_tabular(mem["tab"], seed=sd).fit(summarize(Ps, Ms), y)
                with open(f.with_suffix(".pkl"), "wb") as fh:
                    pickle.dump(model, fh)
            if verbose:
                print("  guardado", f.name, flush=True)
    (out_dir / "members.json").write_text(json.dumps(members, indent=1))


def predict_members(Ps, Ms, out_dir: Path) -> np.ndarray:
    members = json.loads((out_dir / "members.json").read_text())
    total, wsum = 0.0, 0.0
    X = None
    for mem in members:
        pr = 0.0
        for sd in mem["seeds"]:
            f = out_dir / f"{mem['name']}_s{sd}"
            if mem["kind"] == "nn":
                cfg = {**DEFAULT, **mem["cfg"]}
                model = build(cfg)
                model.load_state_dict(torch.load(f.with_suffix(".pt"), weights_only=True))
                pr = pr + predict_proba(model, Ps, Ms, cfg["T"])
            else:
                X = summarize(Ps, Ms) if X is None else X
                with open(f.with_suffix(".pkl"), "rb") as fh:
                    pr = pr + pickle.load(fh).predict_proba(X)
        total = total + mem["weight"] * pr / len(mem["seeds"])
        wsum += mem["weight"]
    return total / wsum


def write_submission(test_root, template, probs, path):
    samples = list_test(test_root, template)
    pred = probs.argmax(1)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["video_id", "predicted_sign"])
        for s, p in zip(samples, pred):
            w.writerow([s.video_id, CLASSES[p]])
    validate_submission(path, template)


def validate_submission(path, template):
    with open(template, newline="", encoding="utf-8") as fh:
        ids = [r["video_id"] for r in csv.DictReader(fh)]
    with open(path, newline="", encoding="utf-8") as fh:
        rd = csv.reader(fh)
        header = next(rd)
        rows = list(rd)
    assert header == ["video_id", "predicted_sign"], header
    got = [r[0] for r in rows]
    assert len(got) == len(set(got)), "IDs duplicados"
    assert set(got) == set(ids) and len(got) == len(ids), "IDs faltantes o extra"
    assert all(len(r) == 2 and r[1] in CLASSES for r in rows), "etiqueta inválida"
    print(f"submission OK: {len(rows)} filas, formato válido")


def predict_test(test_root, template, out_dir: Path):
    samples = list_test(test_root, template)
    Ps, Ms, mir = load_all(samples)  # transformación determinista, muestra por muestra
    return predict_members(Ps, Ms, out_dir), mir
