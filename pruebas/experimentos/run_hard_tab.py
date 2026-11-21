"""Variantes tabulares (ExtraTrees) en la validación exigente y en LOSO.

Uso: python pruebas/experimentos/run_hard_tab.py NOMBRE [...]
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from lsc5.data import find_dataset, list_train, load_all  # noqa: E402
from lsc5.features import EXTRA_GROUPS, GROUPS, augment, stack_fixed  # noqa: E402
from lsc5.tabular import make_tabular, summarize_tensor  # noqa: E402
from lsc5.train import BIMANUAL, loso, set_seed  # noqa: E402

HARD = ROOT / "pruebas" / "experimentos" / "hard"; RES = ROOT / "pruebas" / "experimentos" / "results"
SIGNERS = ["M02", "M03", "M04"]
CONFIGS = {
    "et_angles": dict(groups=GROUPS + EXTRA_GROUPS, aug=0),
    "et_aug2":   dict(groups=None, aug=2),
    "et_angles_aug2": dict(groups=GROUPS + EXTRA_GROUPS, aug=2),
    "et_angles_aug4": dict(groups=GROUPS + EXTRA_GROUPS, aug=4),
    "et_small_aug4":  dict(groups=GROUPS + EXTRA_GROUPS, aug=4, kind="extratrees_small"),
    "et_noface_aug4": dict(groups=["pose", "lh_pos", "lh_shape", "rh_pos", "rh_shape", "lh_dist", "rh_dist", "vel"] + EXTRA_GROUPS,
                           aug=4, kind="extratrees_small"),
    "et_tiny_aug4":   dict(groups=GROUPS + EXTRA_GROUPS, aug=4, kind="extratrees_tiny"),
}


def featurize(P, M, y, groups, n_aug, seed):
    """Resumen de las muestras originales + n_aug copias aumentadas (sólo entrenamiento)."""
    X = [summarize_tensor(P, M, 3, groups)]; Y = [y]
    set_seed(seed)
    for _ in range(n_aug):
        pm = 0.5 * torch.isin(torch.as_tensor(y), torch.tensor(BIMANUAL)).float()
        Pa, Ma = augment(P, M, pm, 1.0, 0.3)
        X.append(summarize_tensor(Pa, Ma, 3, groups)); Y.append(y)
    return np.concatenate(X), np.concatenate(Y)


if __name__ == "__main__":
    S = list_train(find_dataset()[0])
    y = np.array([s.label for s in S]); sg = np.array([s.signer for s in S])
    Ps, Ms, _ = load_all(S)
    P, M = stack_fixed(Ps, Ms, 30)
    for name in sys.argv[1:]:
        c = CONFIGS[name]
        Xte = summarize_tensor(P, M, 3, c["groups"])

        def fit_pred(tr, va, sd):
            Xt, yt = featurize(P[tr], M[tr], y[tr], c["groups"], c["aug"], sd)
            return make_tabular(c.get("kind", "extratrees_f01"), seed=sd).fit(Xt, yt).predict_proba(Xte[va])

        for sd in (0, 1, 2):
            pr = np.full((3, len(y), 5), np.nan, np.float32)
            for k, s in enumerate(SIGNERS):
                tr = np.flatnonzero(sg == s); va = np.flatnonzero(sg != s)
                pr[k, va] = fit_pred(tr, va, sd)
            np.savez(HARD / f"{name}_s{sd}.npz", notta=pr, tta=pr)
            acc = np.mean([(pr[k, sg != s].argmax(1) == y[sg != s]).mean() for k, s in enumerate(SIGNERS)])
            print(f"{name} s{sd}: hard {acc:.4f}", flush=True)
        oof, res = loso(Ps, Ms, y, sg, lambda tr, va: np.mean([fit_pred(tr, va, sd) for sd in (0, 1, 2)], 0), verbose=False)
        np.save(RES / f"{name}_3s_oof.npy", oof)
        (RES / f"{name}_3s.json").write_text(json.dumps(dict(config=c, results=res), indent=1, default=str))
        print(f"{name} LOSO {res['mean']['acc']:.4f} min {res['mean']['min_acc']:.4f}", flush=True)
