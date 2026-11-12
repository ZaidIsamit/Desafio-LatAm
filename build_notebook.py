"""Genera LSC5_solucion.ipynb, autocontenido, a partir del paquete lsc5/ (fuente única de verdad)."""
import re
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parent
MODULES = ["data", "features", "models", "tabular", "train", "ensemble", "efficiency", "analysis"]


def module_code(name: str) -> str:
    src = (ROOT / "lsc5" / f"{name}.py").read_text(encoding="utf-8")
    src = re.sub(r"^from __future__ import annotations\n", "", src, flags=re.M)
    src = re.sub(r"^from \.\w+ import \([^)]*\)\n", "", src, flags=re.M)
    src = re.sub(r"^from \.\w+ import [^\n]*\n", "", src, flags=re.M)
    return src.strip() + "\n"


md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = []
cells.append(md((ROOT / "notebook_parts" / "00_intro.md").read_text(encoding="utf-8")))
cells.append(code((ROOT / "notebook_parts" / "01_setup.py").read_text(encoding="utf-8")))

titles = {
    "data": "## 2. Carga y preprocesamiento determinista por muestra\n\nNormalización al cuerpo, interpolación de huecos de manos y **canonicalización de la mano dominante**. "
            "Todo depende únicamente de la muestra individual, por lo que es inferencia legítima sobre test.",
    "features": "## 4. Features por fotograma y aumentaciones\n\n11 grupos de features (516 por fotograma) y aumentaciones geométricas en el espacio de landmarks, "
                "incluida la **mano fantasma** (mano no dominante estática).",
    "models": "## 5. Arquitecturas\n\n**BiGRU con atención (modelo final)**; Conv1D + Transformer y TCN se evaluaron y se descartaron. La estandarización de features se estima **solo** con el subconjunto de entrenamiento.",
    "tabular": "## 6. Modelos tabulares\n\nEstadísticos temporales de las features + **ExtraTrees** (miembro del modelo final, entrenado también con copias aumentadas) y otros modelos de referencia.",
    "train": "## 7. Entrenamiento y validación Leave-One-Signer-Out",
    "ensemble": "## 8. Ensamble, guardado de pesos, energía (CodeCarbon) e inferencia",
    "efficiency": "## 8.1 Medición de eficiencia (GFLOPs, parámetros, latencia)",
    "analysis": "## 8.2 Herramientas de análisis: parámetros de la seña y robustez",
}
for m in MODULES:
    cells.append(md(titles[m]))
    cells.append(code(module_code(m)))
    if m == "data":
        cells.append(md("## 3. Análisis exploratorio"))
        cells.append(code((ROOT / "notebook_parts" / "03_eda.py").read_text(encoding="utf-8")))

for part in sorted((ROOT / "notebook_parts").glob("1*")):
    if part.suffix == ".md":
        cells.append(md(part.read_text(encoding="utf-8")))
    else:
        cells.append(code(part.read_text(encoding="utf-8")))

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nb["metadata"]["language_info"] = {"name": "python"}
nbf.write(nb, ROOT / "LSC5_solucion.ipynb")
print("Notebook generado:", len(cells), "celdas")
