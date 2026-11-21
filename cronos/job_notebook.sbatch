#!/bin/bash
#SBATCH --job-name=lsc5_notebook
#SBATCH --partition=estudiantes
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x_%j.out
# Ejecuta el notebook de entrega de punta a punta EN Cronos, reentrenando el modelo final y
# midiendo su energía (LSC5_RETRAIN=1). Guarda el resultado ejecutado en LSC5_solucion_cronos.ipynb.
# Enviar desde ~/lsc5:  sbatch cronos/job_notebook.sbatch
source ~/venv_entrenamiento/bin/activate
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
export LSC5_RETRAIN=1 MPLBACKEND=Agg
cd ~/lsc5
echo "Nodo $(hostname) · job $SLURM_JOB_ID · $SLURM_CPUS_PER_TASK CPU · $(date)"
python -u cronos/ejecutar_notebook.py LSC5_solucion.ipynb LSC5_solucion_cronos.ipynb
echo "Fin $(date)"
