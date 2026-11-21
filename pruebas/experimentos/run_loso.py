"""Grilla de experimentos LOSO. Guarda métricas (json) y probabilidades OOF (npy).

Uso: python pruebas/experimentos/run_loso.py NOMBRE [NOMBRE ...]
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from lsc5.data import cpu_threads, find_dataset, list_train, load_all  # noqa: E402
from lsc5.train import loso, nn_fit_predict  # noqa: E402

torch.set_num_threads(cpu_threads())
OUT = ROOT / "pruebas" / "experimentos" / "results"
OUT.mkdir(parents=True, exist_ok=True)

CONFIGS = {
    "gru":            dict(canon=True, cfg=dict(arch="gru", epochs=40)),
    "convtr":         dict(canon=True, cfg=dict(arch="convtr", epochs=40)),
    "gru_nocanon_mirror": dict(canon=False, cfg=dict(arch="gru", epochs=40, p_mirror=0.5)),
    "gru_noaug":      dict(canon=True, cfg=dict(arch="gru", epochs=40, strength=0.0)),
    "gru_mixup":      dict(canon=True, cfg=dict(arch="gru", epochs=40, mixup=0.4)),
    "convtr_mixup":   dict(canon=True, cfg=dict(arch="convtr", epochs=40, mixup=0.4)),
    "gru_strong":     dict(canon=True, cfg=dict(arch="gru", epochs=60, strength=1.5)),
    "convtr_strong":  dict(canon=True, cfg=dict(arch="convtr", epochs=60, strength=1.5)),
    "gru_T32":        dict(canon=True, cfg=dict(arch="gru", epochs=40, T=32)),
    "gru_3seeds":     dict(canon=True, cfg=dict(arch="gru", epochs=40), seeds=(0, 1, 2)),
    "convtr_3seeds":  dict(canon=True, cfg=dict(arch="convtr", epochs=40), seeds=(0, 1, 2)),
    "gru_bimirror":   dict(canon=True, cfg=dict(arch="gru", epochs=40, p_mirror_bi=0.5)),
    "convtr_bimirror": dict(canon=True, cfg=dict(arch="convtr", epochs=40, p_mirror_bi=0.5)),
    "gru_bimirror_mixup": dict(canon=True, cfg=dict(arch="gru", epochs=40, p_mirror_bi=0.5, mixup=0.4)),
    "convtr_bimirror_mixup": dict(canon=True, cfg=dict(arch="convtr", epochs=40, p_mirror_bi=0.5, mixup=0.4)),
    # --- ronda 2: menos capacidad / más regularización ---
    "gru_small_bi":     dict(canon=True, cfg=dict(arch="gru", epochs=40, d=96, h=64, p=0.4, p_mirror_bi=0.5)),
    "gru_small_bi_mix": dict(canon=True, cfg=dict(arch="gru", epochs=40, d=96, h=64, p=0.4, p_mirror_bi=0.5, mixup=0.4)),
    "gru_small_mir":    dict(canon=True, cfg=dict(arch="gru", epochs=40, d=96, h=64, p=0.4, p_mirror=0.5)),
    "gru_small_inv":    dict(canon=True, cfg=dict(arch="gru", epochs=40, d=96, h=64, p=0.4, p_mirror_bi=0.5,
                             groups=["face_local", "lh_pos", "lh_shape", "rh_pos", "rh_shape", "lh_dist", "rh_dist", "vel", "mask"])),
    # --- ronda 3: mano fantasma (mano no dominante estática) ---
    "gru_small_ghost":  dict(canon=True, cfg=dict(arch="gru", epochs=40, d=96, h=64, p=0.4, p_mirror_bi=0.5, p_ghost=0.3)),
    "convtr_small_ghost": dict(canon=True, cfg=dict(arch="convtr", epochs=40, d=96, p=0.4, p_mirror_bi=0.5, p_ghost=0.3)),
    "gru_small_ghost_s12": dict(canon=True, cfg=dict(arch="gru", epochs=40, d=96, h=64, p=0.4, p_mirror_bi=0.5, p_ghost=0.3), seeds=(1, 2)),
    "convtr_small_ghost_s12": dict(canon=True, cfg=dict(arch="convtr", epochs=40, d=96, p=0.4, p_mirror_bi=0.5, p_ghost=0.3), seeds=(1, 2)),
    "gru_ghost_mix_warp_3s": dict(canon=True, cfg=dict(arch="gru", epochs=40, d=96, h=64, p=0.4, p_mirror_bi=0.5, p_ghost=0.3, mixup=0.4, warp=0.3), seeds=(0, 1, 2)),
    "gru_mw_strong_3s": dict(canon=True, cfg=dict(arch="gru", epochs=40, d=96, h=64, p=0.4, p_mirror_bi=0.5, p_ghost=0.3, mixup=0.4, warp=0.3, strength=1.5), seeds=(0, 1, 2)),
    "gru_strong_s0": dict(canon=True, cfg=dict(arch="gru", epochs=40, d=96, h=64, p=0.4, p_mirror_bi=0.5, p_ghost=0.3, mixup=0.4, warp=0.3, strength=1.5), seeds=(0,)),
    "gru_l1_s0": dict(canon=True, cfg=dict(arch="gru", epochs=40, d=96, h=64, p=0.4, p_mirror_bi=0.5, p_ghost=0.3, mixup=0.4, warp=0.3, strength=1.5, layers=1), seeds=(0,)),
    "gru_l1_noface_s0": dict(canon=True, cfg=dict(arch="gru", epochs=40, d=96, h=64, p=0.4, p_mirror_bi=0.5, p_ghost=0.3, mixup=0.4, warp=0.3, strength=1.5, layers=1,
                             groups=["pose", "lh_pos", "lh_shape", "rh_pos", "rh_shape", "lh_dist", "rh_dist", "vel"]), seeds=(0,)),
    # v7: v6 con la mano dominante por el recorrido del centroide de la mano
    "gru_v7_s0": dict(canon=True, cfg=dict(arch="gru", epochs=40, d=96, h=64, p=0.4, p_mirror_bi=0.5, p_ghost=0.3, mixup=0.4, warp=0.3, strength=1.5, layers=1,
                      groups=["pose", "lh_pos", "lh_shape", "rh_pos", "rh_shape", "lh_dist", "rh_dist", "vel"], canon="centroide"), seeds=(0,)),
    "gru_small_ghost_mix": dict(canon=True, cfg=dict(arch="gru", epochs=40, d=96, h=64, p=0.4, p_mirror_bi=0.5, p_ghost=0.3, mixup=0.4)),
}

if __name__ == "__main__":
    S = list_train(find_dataset()[0])
    y = np.array([s.label for s in S]); sg = np.array([s.signer for s in S])
    cache = {}
    for name in sys.argv[1:]:
        c = CONFIGS[name]
        key = (c["canon"], c["cfg"].get("canon", "muneca"))
        if key not in cache:
            cache[key] = load_all(S, canonicalize=key[0], metodo=key[1])[:2]
        Ps, Ms = cache[key]
        print(f"== {name} {c}", flush=True)
        t0 = time.time()
        oof, res = loso(Ps, Ms, y, sg, nn_fit_predict(Ps, Ms, y, c["cfg"], c.get("seeds", (0,))))
        res["time_s"] = time.time() - t0
        np.save(OUT / f"{name}_oof.npy", oof)
        (OUT / f"{name}.json").write_text(json.dumps(dict(config={k: v for k, v in c.items()}, results=res), indent=1, default=str))
        print(flush=True)
