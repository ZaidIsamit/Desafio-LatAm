#!/bin/bash
#SBATCH --job-name=lsc5_barrido
#SBATCH --partition=estudiantes
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x_%j.out
# Barrido de eficiencia y estabilidad (validación exigente, 3 semillas) y tabla de decisión en
# pruebas/experimentos/barrido/tabla.md. Un tamaño por trabajo para usar los 2 trabajos simultáneos:
#   sbatch cronos/job_barrido.sbatch c32
#   sbatch cronos/job_barrido.sbatch c48
#   (opcional) sbatch cronos/job_barrido.sbatch v7 v6   -> modelos de referencia reentrenados en Cronos
source ~/venv_entrenamiento/bin/activate
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
cd ~/lsc5
echo "Nodo $(hostname) · job $SLURM_JOB_ID · $SLURM_CPUS_PER_TASK CPU · $(date)"
python -u pruebas/experimentos/barrido_cronos.py --entrenar "$@"
echo "Fin $(date)"
