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
cells.append(md((ROOT / "notebook_parts" / "textos" / "01_setup.md").read_text(encoding="utf-8")))
cells.append(code((ROOT / "notebook_parts" / "01_setup.py").read_text(encoding="utf-8")))

# El texto que precede al código de cada módulo de lsc5/ vive en notebook_parts/textos/<módulo>.md
for m in MODULES:
    cells.append(md((ROOT / "notebook_parts" / "textos" / f"{m}.md").read_text(encoding="utf-8")))
    cells.append(code(module_code(m)))
    if m == "data":
        cells.append(md((ROOT / "notebook_parts" / "textos" / "03_eda.md").read_text(encoding="utf-8")))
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
