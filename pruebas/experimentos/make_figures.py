"""Genera las figuras del reporte en documentos/figuras/ (sólo datos de entrenamiento / validación)."""
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from sklearn.metrics import confusion_matrix  # noqa: E402

from lsc5 import figures as F  # noqa: E402
from lsc5.data import CLASS_NAMES, find_dataset, list_train, load_all, preprocess  # noqa: E402
from lsc5.features import augment, stack_fixed  # noqa: E402

FIG = ROOT / "documentos" / "figuras"; RES = ROOT / "pruebas" / "experimentos" / "results"; AN = ROOT / "pruebas" / "experimentos" / "analysis"


def main():
    S = list_train(find_dataset()[0])
    y = np.array([s.label for s in S])
    # 1) Pareto precisión vs GFLOPs (validación exigente; v4/v5 = media sobre semillas)
    pts = [dict(name="ExtraTrees solo", acc=93.56, gflops=0.0008), dict(name="v1", acc=95.24, gflops=0.0929, label=(-9, -3, "right")),
           dict(name="v2", acc=98.71, gflops=0.0477, label=(9, -3, "left")),
           dict(name="v3", acc=99.07, gflops=0.0478, label=(9, -3, "left")),
           dict(name="v4", acc=99.00, gflops=0.0162, label=(0, -15, "center")),
           dict(name="v5", acc=99.16, gflops=0.0102, label=(0, -15, "center")),
           dict(name="v6", acc=99.45, gflops=0.0086, label=(-10, 2, "right")),
           # v7 con las versiones de Cronos (v6 en ese mismo entorno: 99,73 %); se eligió por robustez
           dict(name="v7 (final)", acc=99.66, gflops=0.0086, label=(-10, -12, "right"))]
    extra = json.loads((FIG / "pareto_extra.json").read_text()) if (FIG / "pareto_extra.json").exists() else []
    F.pareto(pts + extra, FIG / "pareto.png", final="v7 (final)")
    # 2) Matriz de confusión LOSO del modelo final
    oof = np.load(RES / "gru_v7_s0_oof.npy")
    F.confusion(confusion_matrix(y, oof.argmax(1)), CLASS_NAMES, FIG / "confusion_loso.png",
                "Matriz de confusión LOSO (1.125 videos)")
    # 3) Parámetros fonológicos y 4) robustez
    imp = json.loads((AN / "phonological_importance.json").read_text(encoding="utf-8"))
    # "Presencia de manos" y la normal explícita de la palma resultan redundantes (la orientación ya está
    # implícita en la forma 3D de la mano); se omiten del gráfico y se explica en el reporte.
    # El modelo final no usa el rostro (decisión de diseño, ver figura «rostro.png»).
    imp = {k: v for k, v in imp.items() if k not in ("Presencia de manos", "Orientación de la palma",
                                                      "Rasgos no manuales (rostro)")}
    signs = {"sign_01": "Café", "sign_02": "Aromática", "sign_03": "Hola", "sign_04": "Qué necesitas", "sign_05": "Con gusto"}
    imp = {k: {signs.get(c, c): x for c, x in v.items()} for k, v in imp.items()}
    F.importance(imp, list(signs.values()), FIG / "parametros_lsc.png")
    F.robustness(json.loads((AN / "robustness.json").read_text()), FIG / "robustez.png")
    # 5) Canonicalización y mano fantasma (seña "Hola", sin rostro)
    pick = lambda m, c: next(s for s in S if s.signer == m and s.label == c and s.view == "V01")
    left = np.load(pick("M02", 2).path); right = np.load(pick("M03", 2).path)
    raw_l = preprocess(left, canonicalize=False)[:2]; can_l = preprocess(left, metodo="centroide")[:2]; ref_r = preprocess(right, metodo="centroide")[:2]
    torch.manual_seed(3)
    Pg, Mg = stack_fixed([ref_r[0]], [ref_r[1]], 40)
    Pg, Mg = augment(Pg, Mg, 0.0, 0.0, 1.0)
    F.canonicalization(raw_l, can_l, ref_r, (Pg[0].numpy(), Mg[0].numpy(), True), FIG / "canonicalizacion.png")
    # 6) Hallazgo: con vs sin rostro (validación exigente, por semilla)
    sg = np.array([s.signer for s in S])
    def hard(name, sd):
        p = np.load(ROOT / "pruebas" / "experimentos" / "hard" / f"{name}_s{sd}.npz")["notta"]
        return 100 * np.mean([(p[k, sg != s].argmax(1) == y[sg != s]).mean() for k, s in enumerate(["M02", "M03", "M04"])])
    F.face_finding([hard("gru_l1", i) for i in range(3)], [hard("gru_l1_noface", i) for i in range(3)], FIG / "rostro.png")
    print("figuras:", sorted(p.name for p in FIG.glob("*.png")))


if __name__ == "__main__":
    main()
