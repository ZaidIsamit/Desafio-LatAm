"""Ejecuta LSC5_solucion.ipynb de punta a punta y guarda el resultado con sus salidas.

No requiere Jupyter completo: basta con nbclient, nbformat e ipykernel (cronos/preparar.sh los instala
si faltan). Las banderas del notebook se controlan con variables de entorno (LSC5_RETRAIN=1 reentrena
y mide la energía; LSC5_RUN_LOSO=1 recalcula la validación LOSO).

Uso: python cronos/ejecutar_notebook.py [entrada.ipynb] [salida.ipynb]
"""
import sys
import time
from pathlib import Path

import nbformat
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]
entrada = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "LSC5_solucion.ipynb"
salida = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "LSC5_solucion_cronos.ipynb"

nb = nbformat.read(entrada, as_version=4)
t0 = time.time()
try:
    NotebookClient(nb, timeout=None, kernel_name="python3", resources={"metadata": {"path": str(ROOT)}}).execute()
finally:  # se guarda aunque falle una celda, para poder ver el error
    nbformat.write(nb, salida)
errores = [o for c in nb.cells if c.cell_type == "code" for o in c.get("outputs", []) if o.get("output_type") == "error"]
print(f"{salida.name}: {len(nb.cells)} celdas en {time.time() - t0:.0f} s, {len(errores)} errores")
sys.exit(1 if errores else 0)
