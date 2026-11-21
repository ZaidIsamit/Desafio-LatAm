#!/bin/bash
# Preparación única en Cronos (se ejecuta en la sesión SSH; es liviano).
#   bash ~/lsc5/cronos/preparar.sh
# 1) descomprime solo los landmarks (no los videos), 2) instala codecarbon sin tocar las
# versiones del servidor, 3) verifica que el proyecto importa y encuentra el dataset.
set -e
cd ~/Dataset
if [ ! -d train/landmarks/sign_01 ]; then
  echo "Descomprimiendo landmarks de train..."
  unzip -q -n Train.zip 'train/landmarks/*'
fi
if [ ! -f test/submission_template.csv ]; then
  echo "Descomprimiendo landmarks de test..."
  unzip -q -n Test.zip 'test/landmarks/*' 'test/submission_template.csv'
fi
echo "train: $(find train/landmarks -name '*.npy' | wc -l) archivos (esperado 1125)"
echo "test : $(find test/landmarks -name '*.npy' | wc -l) archivos (esperado 375)"

source ~/venv_entrenamiento/bin/activate
cd ~/lsc5
mkdir -p logs   # Slurm escribe aquí los .out (si la carpeta no existe, el trabajo falla sin aviso)
if ! python -c "import codecarbon" 2>/dev/null; then
  echo "Instalando codecarbon (con las versiones del servidor fijas)..."
  pip install -q -c cronos/constraints.txt codecarbon \
    || echo "AVISO: no se pudo instalar codecarbon (¿sin internet?). Se usará la estimación por tiempo de CPU."
fi
if ! python -c "import nbclient, nbformat, ipykernel" 2>/dev/null; then
  echo "Instalando nbclient/nbformat/ipykernel para ejecutar el notebook (job_notebook)..."
  pip install -q -c cronos/constraints.txt nbclient nbformat ipykernel \
    || echo "AVISO: no se pudo instalar nbclient. job_notebook no correrá; train_final y validar sí."
fi
python - <<'EOF'
import numpy, torch, sklearn
from lsc5.data import find_dataset, list_train
tr, te = find_dataset()
print("OK · numpy", numpy.__version__, "· torch", torch.__version__, "· sklearn", sklearn.__version__)
print("train:", tr, f"({len(list_train(tr))} clips)")
print("test :", te)
try:
    import codecarbon; print("codecarbon", codecarbon.__version__)
except ImportError:
    print("codecarbon NO instalado")
EOF
echo "Listo. Siguiente paso:  cd ~/lsc5 && sbatch cronos/job_final.sbatch && sbatch cronos/job_validar.sbatch"
